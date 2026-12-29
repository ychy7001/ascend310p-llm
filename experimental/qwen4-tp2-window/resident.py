# SPDX-License-Identifier: Apache-2.0
"""Loopback-only experiment. A single executor owns all request-side engine calls."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from uuid import uuid4

from aiohttp import web

MODEL = "qwen4"


def normalize(item):
    if not isinstance(item, dict) or not isinstance(item.get("content"), list):
        return item
    if item.keys() - {"role", "type", "content"} or item.get("type", "message") != "message":
        raise ValueError
    kind = "output_text" if item.get("role") == "assistant" else "input_text"
    parts = item["content"]
    if not all(isinstance(p, dict) and p.keys() == {"type", "text"} and p["type"] == kind
               and isinstance(p["text"], str) for p in parts):
        raise ValueError
    return dict(role=item.get("role"), content="".join(p["text"] for p in parts))


def parse(body, responses):
    if responses and isinstance(body, dict) and body.get("store") is False:
        body = {k: v for k, v in body.items() if k != "store"}
    src, cap = ("input", "max_output_tokens") if responses else ("messages", "max_tokens")
    if not isinstance(body, dict) or body.keys() - {src, cap, "model", "stream", "temperature"}:
        raise ValueError
    limit = body.get(cap, 256)
    stream = body.get("stream", False)
    temp = body.get("temperature", 0)
    if (body.get("model") != MODEL or type(limit) is not int or not 1 <= limit <= 2048
            or type(stream) is not bool or type(temp) not in (float, int) or temp != 0):
        raise ValueError
    messages = body.get(src)
    if responses and isinstance(messages, str):
        messages = [dict(role="user", content=messages)]
    if not isinstance(messages, list) or not messages:
        raise ValueError
    if responses:
        messages = [normalize(item) for item in messages]
    role = "user"
    for i, item in enumerate(messages):
        if (not isinstance(item, dict) or item.keys() != {"role", "content"}
                or not isinstance(item["content"], str) or not item["content"].strip()):
            raise ValueError
        if i == 0 and item["role"] == "system":
            continue
        if item["role"] != role:
            raise ValueError
        role = "assistant" if role == "user" else "user"
    if role != "assistant":
        raise ValueError
    return messages, limit, stream


def encode(engine, messages, limit):
    import window
    ids = list(engine.get_tokenizer().apply_chat_template(
        messages, add_generation_prompt=True, reasoning_effort="off",
        tokenize=True, return_dict=False))
    window.validate(len(ids), limit)
    return ids


def generate(engine, key, ids, limit):
    from qwen4.engine_config import STOP_IDS
    from vllm import SamplingParams
    core = engine.llm_engine
    engine.collective_rpc("prepare_window")
    params = SamplingParams(temperature=0, max_tokens=limit, stop_token_ids=list(STOP_IDS))
    core.add_request(key, {"prompt_token_ids": ids}, params)
    done = False
    previous = ""
    try:
        while not done:
            for reply in core.step():
                if reply.request_id != key:
                    raise RuntimeError("unexpected scheduler owner")
                out, = reply.outputs
                done = reply.finished
                if not out.text.startswith(previous):
                    raise RuntimeError("non-cumulative text")
                if done and (reply.metrics.is_corrupted or reply.metrics.num_preemptions
                             or out.finish_reason not in ("stop", "length")
                             or list(reply.prompt_token_ids) != ids):
                    raise RuntimeError("incorrect engine completion")
                yield out.text, out.text[len(previous):], out.finish_reason, len(out.token_ids)
                previous = out.text
    finally:
        if not done:
            core.abort_request([key])


def packet(key, responses, stream, text, reason, count, size):
    base = dict(id=key, model=MODEL)
    if responses:
        status = {None: "in_progress", "stop": "completed", "length": "incomplete"}[reason]
        result = dict(**base, object="response", status=status, output=[])
        if reason:
            part = dict(type="output_text", text=text, annotations=[])
            result["output"] = [dict(id="msg_"+key, type="message", role="assistant",
                                     status=status, content=[part])]
            result["usage"] = dict(input_tokens=size, output_tokens=count, total_tokens=size+count)
            if reason == "length":
                result["incomplete_details"] = dict(reason="max_output_tokens")
        return result
    choice = dict(index=0, finish_reason=reason)
    choice["delta" if stream else "message"] = dict(role="assistant", content=text)
    result = dict(**base, object="chat.completion.chunk" if stream else "chat.completion",
                  choices=[choice])
    if not stream:
        result["usage"] = dict(prompt_tokens=size, completion_tokens=count, total_tokens=size+count)
    return result


async def event(resp, data, name=None):
    prefix = f"event: {name}\n" if name else ""
    if name:
        data = dict(type=name, **data)
    await resp.write(f"{prefix}data: {json.dumps(data)}\n\n".encode())


def application(engine, executor):
    app = web.Application(client_max_size=2**20)
    busy = False

    async def health(request):
        return web.json_response(dict(busy=busy))

    async def models(request):
        return web.json_response(dict(object="list", data=[dict(id=MODEL, object="model")]))

    async def handle(request):
        nonlocal busy
        responses = request.path == "/v1/responses"
        try:
            messages, limit, stream = parse(await request.json(), responses)
        except (TypeError, ValueError, RecursionError):
            raise web.HTTPBadRequest(text="Expected greedy text request")
        if busy:
            raise web.HTTPTooManyRequests(headers={"Retry-After": "2"})
        busy = True
        run = partial(asyncio.get_running_loop().run_in_executor, executor)
        gen = None
        try:
            try:
                ids = await run(encode, engine, messages, limit)
            except (TypeError, ValueError, OverflowError):
                raise web.HTTPBadRequest(text="Invalid input or context overflow")
            key = uuid4().hex
            render = partial(packet, key, responses, stream, size=len(ids))
            gen = generate(engine, key, ids, limit)
            if stream:
                resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await resp.prepare(request)
                if responses:
                    await event(resp, dict(response=render("", None, 0)), "response.created")
            while request.transport is not None and not request.transport.is_closing():
                chunk = await run(next, gen, None)
                if chunk is None:
                    raise RuntimeError("missing terminal event")
                text, delta, reason, count = chunk
                if not stream:
                    if reason:
                        return web.json_response(render(text, reason, count))
                    continue
                if responses:
                    if delta:
                        await event(resp, dict(delta=delta, item_id="msg_"+key, output_index=0,
                                               content_index=0), "response.output_text.delta")
                    if reason:
                        await event(resp, dict(text=text, item_id="msg_"+key, output_index=0,
                                               content_index=0), "response.output_text.done")
                        result = render(text, reason, count)
                        await event(resp, dict(response=result), "response."+result["status"])
                else:
                    await event(resp, render(delta, reason, count))
                    if reason:
                        await resp.write(b"data: [DONE]\n\n")
                if reason:
                    await resp.write_eof()
                    return resp
            raise ConnectionResetError
        except ConnectionResetError:
            return web.Response(status=499)
        finally:
            if gen is not None:
                await run(gen.close)
            busy = False

    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", handle)
    app.router.add_post("/v1/responses", handle)
    return app


async def serve(engine, smoke):
    with ThreadPoolExecutor(max_workers=1) as executor:
        runner = web.AppRunner(application(engine, executor), access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 8000).start()
            print("LISTEN 127.0.0.1:8000")
            if smoke:
                from smoke import exercise
                await exercise()
            else:
                await asyncio.Event().wait()
        finally:
            await runner.cleanup()

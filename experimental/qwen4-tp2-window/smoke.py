# SPDX-License-Identifier: Apache-2.0
"""Finite client for the isolated server. No credentials or production requests."""
import asyncio
import json
import time

from aiohttp import ClientSession, ClientTimeout

CHAT = "/v1/chat/completions"
RESP = "/v1/responses"


def require(ok, name):
    if not ok:
        raise RuntimeError(name)
    print("PASS", name)


async def exercise():
    question = "只输出会议代号，不加标点。会议代号是青松539。"
    chat = dict(model="qwen4", messages=[dict(role="user", content=question)], max_tokens=32)
    async with ClientSession("http://127.0.0.1:8000", timeout=ClientTimeout(total=180)) as c:
        async def busy():
            async with c.get("/health", timeout=3) as resp:
                return (await resp.json())["busy"]

        async def reject(path, payload, code):
            async with c.post(path, json=payload, timeout=5) as resp:
                require(resp.status == code, f"{path} {code}")

        require(not await busy(), "ready")
        async with c.get("/v1/models") as resp:
            require((await resp.json())["data"][0]["id"] == "qwen4", "models")
        await reject(CHAT, dict(chat, max_tokens=2049), 400)
        await reject(CHAT, dict(chat, temperature=0.7), 400)
        await reject(CHAT, dict(chat, tools=[]), 400)
        await reject(RESP, dict(model="qwen4", input="1 "*100000, stream=True), 400)
        async with c.post(CHAT, json=chat) as resp:
            require(resp.status == 200, "chat status")
            result = await resp.json()
            answer = result["choices"][0]["message"]["content"]
            require(answer.strip() == "青松539", "chat answer")

        payload = dict(chat, messages=[dict(role="user", content="列举一百个不同的汉字并逐个解释含义。")],
                       stream=True, max_tokens=512)
        async with c.post(CHAT, json=payload) as resp:
            require(resp.status == 200 and await busy(), "health during inference")
            await reject(CHAT, chat, 429)
            async for line in resp.content:
                if line.startswith(b"data: ") and json.loads(line[6:])["choices"][0]["delta"]["content"]:
                    resp.close()
                    break
            else:
                raise RuntimeError("no streamed output to cancel")
        for _ in range(100):
            if not await busy():
                break
            await asyncio.sleep(0.05)
        require(not await busy(), "disconnect releases slot")

        items = [dict(role="user", content=[dict(type="input_text", text=question)])]
        for path, payload in ((CHAT, chat), (RESP, dict(model="qwen4", input=items, store=False))):
            async with c.post(path, json=dict(payload, stream=True)) as resp:
                require(resp.status == 200 and resp.content_type == "text/event-stream", "SSE")
                parts, terminal, done = [], False, False
                async for line in resp.content:
                    if not line.startswith(b"data: "):
                        continue
                    if line.strip() == b"data: [DONE]":
                        terminal = True
                        continue
                    data = json.loads(line[6:])
                    if path == CHAT:
                        parts.append(data["choices"][0]["delta"]["content"])
                    elif data["type"] == "response.output_text.delta":
                        parts.append(data["delta"])
                    elif data["type"] == "response.output_text.done":
                        done = data["text"] == "".join(parts) == answer
                    elif data["type"] == "response.completed":
                        require(done, "output_text.done before completed")
                        terminal = data["response"]["output"][0]["content"][0]["text"] == answer
                require(terminal and len(parts) > 1 and "".join(parts) == answer, path+" replay")

        messages = [dict(role="system", content="你是会议助手，只输出代号。"),
                    dict(role="user", content="记住代号：青松539。"),
                    dict(role="assistant", content="已记录。"),
                    dict(role="user", content="".join(f"例会{i}：进度正常。\n" for i in range(3200))
                         + "之前要求你记住的代号是什么？只输出代号，不加标点。")]
        start = time.monotonic()
        async with c.post(RESP, json=dict(model="qwen4", input=messages, max_output_tokens=32)) as resp:
            require(resp.status == 200, "multi-turn status")
            result = await resp.json()
            print("LONG", result["usage"], time.monotonic()-start)
            require(result["usage"]["input_tokens"] > 16384
                    and result["output"][0]["content"][0]["text"].strip() == answer.strip(),
                    "multi-turn retrieval")

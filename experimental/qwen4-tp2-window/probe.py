# SPDX-License-Identifier: Apache-2.0
"""Experimental single-slot TP2 on the pinned Preview 2 overlay."""
from hashlib import sha256
import json
import time


def open_engine():
    import torch_npu
    from qwen4.engine_config import offline_engine
    return offline_engine(
        "/weights", "/weights", capacity=83968, max_seqs=1, mtp=0, metrics=True,
        reuse_input_scale=True, prefill_gdn_dir="/kit/gdn-vector/lib", whole_wy=True,
        align_hc_inject=True, join_hc_inject=True, prefill_hc_dir="/kit/prefill-hc/lib",
        qsa_prefill_dir="/kit/qsa-prefill/lib", prefill_merge_dir="/kit/moe-merge/lib",
        half_attention_sum=True, join_prefill_inputs=True,
        prefill_scale_dir="/kit/w8-scale/lib", prefill_swiglu_dir="/kit/w8-scale/lib",
        worker_cls="worker.DualWorker")


def prompt(tok, n):
    query = "只输出立项代号、负责人、验收码，用英文逗号分隔，不要解释。"
    marker = "PLACEHOLDER"
    ids = list(tok.apply_chat_template([dict(role="user", content=marker+"\n"+query)],
               reasoning_effort="off", add_generation_prompt=True, tokenize=True, return_dict=False))
    def enc(text):
        return tok.encode(text, add_special_tokens=False)
    part = enc(marker)
    i, = [k for k in range(len(ids)) if ids[k:k+len(part)] == part]
    ids, end = ids[:i], ids[i+len(part):]
    filler = enc("".join(f"第{i}轮例会：进度正常，仍需检查{i*29%1973}条记录。\n" for i in range(n//12)))
    for pos, fact in [(n//8, "立项代号是青松539"), (n*5//8, "负责人是顾北"), (n-512, "验收码是ZK832")]:
        ids.extend(filler[len(ids):pos])
        ids.extend(enc("\n重要决议："+fact+"。\n"))
    ids.extend(filler[len(ids):n-len(end)])
    ids.extend(end)
    if len(ids) != n:
        raise ValueError("invalid input length")
    return ids


def boundary(engine, tok):
    import window
    from vllm import SamplingParams

    ids = prompt(tok, 81920)
    window.validate(len(ids), 2048)
    engine.collective_rpc("prepare_window")
    params = SamplingParams(temperature=0, max_tokens=2048, ignore_eos=True, detokenize=False)
    result, = engine.generate([dict(prompt_token_ids=ids)], params, use_tqdm=False)
    out, = result.outputs
    m = result.metrics
    stats = engine.collective_rpc("snapshot")
    print("BOUNDARY", json.dumps(dict(ttft=m.first_token_latency,
          span=m.last_token_ts-m.first_token_ts, ranks=stats, size=len(out.token_ids))))
    if (not result.finished or m.is_corrupted or m.num_preemptions
            or list(result.prompt_token_ids) != ids or len(out.token_ids) != 2048
            or out.finish_reason != "length"):
        raise RuntimeError("full generation failed")
    check_ranks(stats, 81920, 2048)


def check_ranks(stats, n, output):
    if sorted(r["rank"] for r in stats) != [0, 1] or not all(
            r["graph"] and r["length"] == n + output - 1
            and r["slot"] == n + output - 2 for r in stats):
        raise RuntimeError("inconsistent TP2 state")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--boundary", action="store_true")
    mode.add_argument("--http-smoke", action="store_true")
    mode.add_argument("--serve", action="store_true")
    args = parser.parse_args()
    import window
    start = time.monotonic()
    with open_engine() as engine:
        print("LOAD", time.monotonic() - start)
        if args.http_smoke or args.serve:
            import asyncio
            import resident
            asyncio.run(resident.serve(engine, args.http_smoke))
            print("HTTP FINISHED")
            return
        tok = engine.get_tokenizer()
        if args.boundary:
            boundary(engine, tok)
        for n in ((4096,) if args.boundary else (4096, 16384, 32768, 65536, 81920, 4096)):
            ids = prompt(tok, n)
            print("START", n)
            result = window.generate(engine, ids, 96)
            out, = result.outputs
            stats = engine.collective_rpc("snapshot")
            row = dict(n=n, output=len(out.token_ids), reason=out.finish_reason,
                       answer=out.text.strip(), ttft=result.metrics.first_token_latency,
                       span=result.metrics.last_token_ts-result.metrics.first_token_ts,
                       digest=sha256(json.dumps(list(out.token_ids)).encode()).hexdigest(),
                       ranks=stats)
            print("MEASURE", json.dumps(row, ensure_ascii=False, allow_nan=False))
            check_ranks(stats, n, len(out.token_ids))
            if row["answer"] != "青松539,顾北,ZK832" or row["reason"] != "stop":
                raise RuntimeError("retrieval mismatch")
    print("CLOSED")


if __name__ == "__main__":
    main()

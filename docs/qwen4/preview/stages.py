# SPDX-License-Identifier: Apache-2.0
"""Single-stream cumulative switches on the published image, not upstream defaults."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

STEPS = ("base", "vector", "kit", "mtp")
LIBS = ("hc_dir", "gdn_dir", "vector_dir", "gate_dir", "merge_dir", "route_dir", "router_dir", "scale_dir")


def options(tp, stage, a):
    if tp not in (1, 2) or stage not in STEPS:
        raise ValueError("unknown arm")
    full = stage in ("kit", "mtp")
    enabled = LIBS if full else LIBS[:4] if stage == "vector" else ()
    paths = {k: getattr(a, "gdn_gate_dir" if k == "gate_dir" else k) for k in enabled}
    return dict(paths, eco=a.eco, extension=a.extension, metrics=True, capacity=1024, max_seqs=8,
                mtp=a.mtp if stage == "mtp" else 0, pack_shared=full and a.pack_shared,
                join_projections=full and a.join_projections)


def run(engine, profile, depth):
    from vllm import SamplingParams
    from qwen4_preview import PROFILES, digest, prompt

    tp, _, batch = PROFILES[profile]
    seed = prompt(engine.get_tokenizer())
    prompts = [seed[:512-48*i] for i in range(batch)]
    output = 64 if batch == 1 else 32

    def counters():
        ranks = engine.collective_rpc("qwen4_stats")
        if len(ranks) != tp or any(r != ranks[0] for r in ranks):
            raise ValueError("rank accounting drift")
        # Preserve the before image even if an in-process runner returns mutable stats.
        return {k: dict(v) if isinstance(v, dict) else v for k, v in ranks[0].items()}

    trials = []
    for trial in range(6):
        forced = trial < 5
        requests = [dict(prompt_token_ids=list(ids)) for ids in prompts]
        params = SamplingParams(temperature=0, ignore_eos=forced, detokenize=False, max_tokens=output)
        before = counters()
        start = perf_counter()
        replies = engine.generate(requests, params, use_tqdm=False)
        wall = perf_counter()-start
        after = counters()
        if after.get("depth", 0) != depth or after["preempted"] or ("packs" in after) != (profile == "w8-b8"):
            raise ValueError("profile or preemption")
        rows = []
        for ids, reply in zip(prompts, replies, strict=True):
            item, = reply.outputs
            m = reply.metrics
            tokens = list(item.token_ids)
            if (not reply.finished or m.num_preemptions or m.is_corrupted or
                    (forced and (item.finish_reason != "length" or len(tokens) != output)) or
                    not 0 < len(tokens) <= output or list(reply.prompt_token_ids) != ids):
                raise ValueError("invalid generation")
            rows.append(dict(input=len(ids), prompt=digest(ids), output=len(tokens),
                             reason=item.finish_reason, result=digest(tokens), ttft=m.first_token_latency,
                             first=m.first_token_ts, last=m.last_token_ts))

        def delta(key):
            return {k: v-before.get(key, {}).get(k, 0) for k, v in after.get(key, {}).items()
                    if v != before.get(key, {}).get(k, 0)}

        counts = {k: after.get(k, 0)-before.get(k, 0) for k in ("prefill", "proposed", "accepted")}
        trials.append(dict(trial=trial, forced=forced, wall=wall, rows=rows, waves=delta("waves"),
                           packs=delta("packs"), committed=delta("committed"), **counts))
        print("pair trial", depth, trial, flush=True)
    return dict(profile=profile, depth=depth, samples=trials)


def main(tp, stage):
    import torch_npu  # noqa: F401
    import qwen4_preview
    from qwen4.engine_config import offline_engine
    from run_qwen4_310p import arguments

    # Use the image's benchmark tokenizer and input generator and withhold raw output IDs.
    if hashlib.sha256(Path(qwen4_preview.__file__).read_bytes()).hexdigest() != (
            "eb07b47537b8c90d68a67ccdd68f455c2cd922ee491c751ed9dda08f421510b3"):
        raise ValueError("unexpected benchmark")

    name = "w4-b1" if tp == 1 else "w8-b1"
    args = ["--source", "/source", "--banks", "/banks", "--capacity", "1024", "--max-seqs", "8",
            "--decode-kit", "/kit", "--mtp", "1" if tp == 1 else "3"]
    if tp == 1:
        args += ["--eco", "/eco", "--extension", "/int4/qwen36_int4_custom.so"]
    a = arguments(args + ["slot"])
    opt = options(tp, stage, a)
    with offline_engine(a.source, a.banks, **opt) as engine:
        data = run(engine, name, opt["mtp"])
        ranks = engine.collective_rpc("qwen4_stats")
        if len(ranks) != tp or any(r != ranks[0] for r in ranks):
            raise ValueError("rank drift")
        # Counts describe graph construction, not timed replay frequency.
        data["calls"] = {k.removesuffix("_build_calls"): sum(v.values())
                         for k, v in ranks[0].items() if k.endswith("_build_calls")}
        data["stage"] = stage
    print("STEPS", json.dumps(data, allow_nan=False), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])

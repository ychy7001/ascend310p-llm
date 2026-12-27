# SPDX-License-Identifier: Apache-2.0
"""Offline greedy benchmark with a synthetic input; no private corpus or teacher."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter


PROFILES = {"w4-b1": (1, 1, 1), "w8-b1": (2, 3, 1),
            "w4-b8": (1, 1, 8), "w8-b8": (2, 1, 8)}
ROOT = Path(__file__).resolve().parents[2]


def prompt(tokenizer):
    text = """Technical notebook: tracking a delay in a municipal water meter network.

During the first field visit the team found a stable pressure reading but irregular
timestamps at the west reservoir. The sensor sends one packet per minute. Two
packets arrived together every fourth minute, although the counter did not reset.
At the east reservoir the same firmware delivered each update on time.

We moved a spare gateway to the west pump house. The spare kept its original
clock, antenna and power supply. A mirrored port allowed us to measure arrival
times before the messages reached the database. The delay was already visible
on that port. Removing the dashboard from the test made no measurable difference.

On Tuesday the maintenance crew swapped the antennas and recorded the signal
strength at both sites. The radio link improved by six decibels. Packet timing
did not change. We then connected the meter directly to a laptop using a short
cable, without the usual bridge. For the next hour every reading arrived within
two seconds of the expected time. The error returned when we restored the bridge.

The bridge vendor describes a low power mode that buffers traffic when the
line is idle. Its manual lists a default threshold of three minutes and gives a
command for querying the current setting. Our first query returned an empty field.
A newer utility reported that the installation profile had enabled the option,
even though the web interface showed it as disabled. The east profile had been
created before this option was added.

To avoid losing records, the team installed a second logger before changing any
settings. We used separate files for raw frames and decoded values, and recorded
the local clock offset every ten minutes. In the first trial we disabled buffering
for a single channel, leaving the other channels unchanged. In the next trial we
restored the previous configuration and disconnected the external logger. Finally
we changed the power profile on all channels and repeated the original field test.

The comparison table includes packet count, median delay, maximum delay, battery
voltage and the number of missing records. We excluded the first ten minutes
after each restart because the clock service takes several minutes to converge.
No attempt was made to fill gaps by interpolation. We also reviewed the event
logs for power interruptions, firmware upgrades and changes in network topology.

The following section explains how we interpreted the measurements and which
settings the operations team should retain. First, we compared the two sites
using their unfiltered arrival times, then repeated the comparison after removing
maintenance windows. Our main observation was that the difference between the
two sets of readings could be traced to"""
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) < 512:
        raise ValueError(f"not enough input tokens: {len(ids)}")
    return ids[:512]


def digest(ids):
    return sha256(json.dumps(list(ids), separators=(",", ":")).encode("ascii")).hexdigest()


def run(engine, profile):
    from vllm import SamplingParams

    tp, depth, batch = PROFILES[profile]
    seed = prompt(engine.get_tokenizer())
    prompts = [seed[:512-48*i] for i in range(batch)]
    output = 64 if batch == 1 else 32

    def counters():
        ranks = engine.collective_rpc("qwen4_stats")
        if len(ranks) != tp or any(r != ranks[0] for r in ranks):
            raise ValueError("rank accounting drift")
        return ranks[0]

    samples = []
    for trial in range(5):
        requests = [dict(prompt_token_ids=list(ids)) for ids in prompts]
        params = SamplingParams(temperature=0, ignore_eos=True, detokenize=False, max_tokens=output)
        before = counters()
        start = perf_counter()
        replies = engine.generate(requests, params, use_tqdm=False)
        wall = perf_counter()-start
        after = counters()
        rows = []
        for ids, reply in zip(prompts, replies, strict=True):
            item, = reply.outputs
            m = reply.metrics
            if (not reply.finished or m.num_preemptions or m.is_corrupted or
                    item.finish_reason != "length" or len(item.token_ids) != output or
                    list(reply.prompt_token_ids) != ids):
                raise ValueError("invalid generation")
            rows.append(dict(input=len(ids), prompt=digest(ids), output=len(item.token_ids),
                             result=digest(item.token_ids), ttft=m.first_token_latency,
                             first=m.first_token_ts, last=m.last_token_ts))
        waves = {b: count-before["waves"].get(b, 0) for b, count in after["waves"].items()}
        samples.append(dict(trial=trial, wall=wall, rows=rows, waves=waves,
                            accepted=after["accepted"]-before["accepted"],
                            proposed=after["proposed"]-before["proposed"],
                            prefill=after["prefill"]-before["prefill"]))
        if after["depth"] != depth or ("packs" in after) != (profile == "w8-b8"):
            raise ValueError("incorrect model profile")
        print("finished trial", trial, flush=True)
    return dict(profile=profile, samples=samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    name = parser.parse_args().profile
    tp, depth, batch = PROFILES[name]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      TORCH_DEVICE_BACKEND_AUTOLOAD="0", VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="30")
    sys.path.insert(0, str(ROOT/"tools"))
    sys.path.insert(0, str(ROOT/"runtime/vllm_ascend/_310p/models"))
    from run_qwen4_310p import arguments
    import torch_npu  # noqa: F401
    from qwen4.engine_config import offline_engine

    flags = ["--source", "/source", "--banks", "/banks", "--decode-kit", "/kit",
             "--max-seqs", "8", "--capacity", "1024", "--mtp", str(depth)]
    if tp == 1:
        flags += ["--eco", "/eco", "--extension", "/int4/qwen36_int4_custom.so"]
    elif batch == 8:
        flags.append("--packed-prefill")
    a = arguments(flags + ["slot"] * batch)
    with offline_engine(a.source, a.banks, metrics=True, eco=a.eco, extension=a.extension,
                        capacity=a.capacity, max_seqs=a.max_seqs, mtp=a.mtp, kv_int8=a.kv_int8,
                        packed_prefill=a.packed_prefill, pack_shared=a.pack_shared, fuse_shared=a.fuse_shared,
                        merge_dir=a.merge_dir, hc_dir=a.hc_dir, gdn_dir=a.gdn_dir, vector_dir=a.vector_dir,
                        gate_dir=a.gdn_gate_dir, join_projections=a.join_projections, pages_dir=a.qsa_pages_dir,
                        route_dir=a.route_dir, router_dir=a.router_dir, scale_dir=a.scale_dir) as engine:
        result = run(engine, name)
    print("PREVIEW", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

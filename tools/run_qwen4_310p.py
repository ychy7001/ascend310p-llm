#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run greedy chat requests inside the pinned Qwen4 310P environment."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


# Directory and companion device library in ascend-310p-kernels' decode build.
KIT = {
    "merge_dir": ("moe-merge", "merge"),
    "hc_dir": ("hc-norm", "hc"),
    "gdn_dir": ("gdn-vector", "gdn"),
    "vector_dir": ("decode-vector", "vector"),
    "gdn_gate_dir": ("gdn-gate", "gate"),
    "qsa_pages_dir": ("qsa-pages", "pages"),
    "route_dir": ("moe-route", "route"),
    "router_dir": ("moe-router", "router"),
    "scale_dir": ("w8-scale", "scale"),
}


def select_kit(args):
    if args.join_projections or args.pack_shared or any(getattr(args, key) for key in KIT):
        raise ValueError("--decode-kit replaces individual optimization flags")
    keys = ["merge_dir", "hc_dir", "gdn_dir", "vector_dir"]
    if len(args.prompts) == 1 and args.mtp == (1 if args.eco else 3):
        args.join_projections = not args.eco
        if args.capacity == 1024 and args.max_seqs == 8:
            if not args.eco:
                keys.extend(("gdn_gate_dir", "route_dir"))
        elif args.capacity == 4096 and args.max_seqs == 1 and not (args.eco and args.kv_int8):
            keys.extend(("gdn_gate_dir", "qsa_pages_dir"))
        else:
            raise ValueError("kit single-stream profiles: 1024/8 slots or 4096/1 slot (INT8 KV only on W8)")
    elif not (args.capacity == 1024 and args.max_seqs == 8 and len(args.prompts) > 1 and args.mtp == 1):
        raise ValueError("kit profiles: one W4 K1 or W8 K3 prompt, or multiple K1 prompts at 1024/8 slots")

    root = args.decode_kit.resolve(strict=True)
    listed = {}
    for line in (root / "LIBRARIES.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if path in listed:
            raise ValueError(f"duplicate library in decode kit: {path}")
        listed[path] = digest
    # Seven- and eight-operator kits predate one or both additions. A
    # listed file or a directory alone still counts as an attempted upgrade.
    def present(key):
        op = KIT[key][0]
        return (root / op).exists() or any(p.startswith(op + "/") for p in listed)

    if args.packed_prefill and (args.eco or len(args.prompts) == 1 or not present("scale_dir")):
        raise ValueError("packed kit prefill needs the nine-operator W8 multi-prompt K1 profile")
    if not args.kv_int8 and present("scale_dir"):
        if not present("router_dir"):
            raise ValueError("the scale profile requires router projection")
        keys.extend(("router_dir", "scale_dir"))
        args.pack_shared = args.eco is not None
        if not args.eco:
            args.join_projections = True
            for key in ("gdn_gate_dir", "route_dir"):
                if key not in keys:
                    keys.append(key)
    elif args.capacity == 1024 and len(args.prompts) == 1 and present("router_dir"):
        keys.append("router_dir")
    for key in keys:
        op, device = KIT[key]
        folder = Path(op, "lib")
        for name in (op.replace("-", "_"), device + "_device"):
            lib = folder / f"lib{name}.so"
            if listed.get(str(lib)) != sha256((root / lib).read_bytes()).hexdigest():
                raise ValueError(f"missing or mismatched decode kit digest: {lib}")
        setattr(args, key, root / folder)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="original BF16 Qwen4-35B-A3B directory")
    parser.add_argument("--banks", type=Path, required=True, help="native W4 tiles or the TP2 W8 export")
    parser.add_argument("--eco", type=Path, help="Eco-Tech checkpoint for W4 TP1")
    parser.add_argument("--extension", type=Path, help="verified native INT4 library for W4 TP1")
    parser.add_argument("--mtp", type=int, choices=range(4), default=0)
    parser.add_argument("--capacity", type=int, default=None)
    parser.add_argument("--w4-8k", action="store_true",
                        help="experimental single-request Eco W4 K0, max 8192 input and 64 output tokens")
    parser.add_argument("--kv-int8", action="store_true", help="opt in to paged decode with INT8 KV")
    parser.add_argument("--packed-prefill", action="store_true", help="share token-wise prompt projections")
    parser.add_argument("--decode-kit", type=Path, help="trusted decode build root; use a tested profile")
    parser.add_argument("--merge-dir", type=Path, help="trusted directory with the two native Top8 merge libraries")
    parser.add_argument("--hc-dir", type=Path, help="trusted directory with the native HC normalization libraries")
    parser.add_argument("--gdn-dir", type=Path, help="trusted directory with the native GDN vector libraries")
    parser.add_argument("--vector-dir", type=Path, help="trusted directory with HC/QSA/expert vector libraries")
    parser.add_argument("--gdn-gate-dir", type=Path, help="trusted directory with GDN beta and decay libraries")
    parser.add_argument("--qsa-pages-dir", type=Path, help="trusted directory with fused QSA page lookup libraries")
    parser.add_argument("--route-dir", type=Path, help="trusted directory with W8 Top8 grouping libraries")
    parser.add_argument("--router-dir", type=Path, help="trusted directory with target FP32 router projection libraries")
    parser.add_argument("--scale-dir", type=Path, help="trusted directory with explicit W8 per-token scale libraries")
    parser.add_argument("--join-projections", action="store_true", help="combine target GDN and QSA input matrices")
    parser.add_argument("--pack-shared", action="store_true", help="prepack Eco FP16 shared expert projections")
    parser.add_argument("--fuse-shared", action="store_true", help="include the shared W8 expert in grouped decode")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--max-seqs", type=int, choices=range(1, 9),
                        help="resident request slots (defaults to the number of prompts)")
    parser.add_argument("prompts", nargs="+")
    args = parser.parse_args(argv)
    if args.w4_8k:
        if (args.capacity is not None or args.max_seqs not in (None, 1) or len(args.prompts) != 1
                or args.eco is None or args.extension is None or args.mtp or args.kv_int8
                or args.packed_prefill or args.decode_kit or args.pack_shared or args.join_projections
                or args.fuse_shared or any(getattr(args, k) for k in KIT) or not 1 <= args.max_tokens <= 64):
            parser.error("--w4-8k requires one plain Eco W4 K0 request, no capacity override, output 1..64")
        args.capacity = 8448
    elif args.capacity is None:
        args.capacity = 1024
    if not args.max_seqs:
        args.max_seqs = 8 if args.decode_kit and args.capacity == 1024 else len(args.prompts)
    if len(args.prompts) > args.max_seqs or args.max_seqs > 8 or any(not s.strip() for s in args.prompts):
        parser.error("pass one to eight nonempty prompts, up to --max-seqs")
    if not args.w4_8k and (not 16 <= args.capacity <= 4096 or not 1 <= args.max_tokens < args.capacity):
        parser.error("need 16..4096 capacity and a smaller positive output budget")
    paged = args.capacity + args.mtp > 2048
    if (paged and args.max_seqs != 1) or ((args.kv_int8 or args.qsa_pages_dir) and not paged):
        parser.error("paged QSA needs one slot; INT8 KV or native page lookup requires paged QSA")
    if args.packed_prefill and args.max_seqs == 1:
        parser.error("packed prefill needs multiple slots")
    if (args.eco is None) != (args.extension is None):
        parser.error("pass both --eco and --extension for TP1 or neither for TP2")
    if args.route_dir and args.eco and not args.mtp:
        parser.error("Eco uses --route-dir only in the MTP draft")
    if args.pack_shared and args.eco is None:
        parser.error("--pack-shared requires Eco W4")
    if args.decode_kit:
        try:
            select_kit(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.fuse_shared and (args.eco is not None or args.route_dir is None
                             or (args.decode_kit and (not args.scale_dir or args.capacity != 1024
                                                     or len(args.prompts) != 1))):
        parser.error("--fuse-shared requires W8 TP2 with --route-dir or the nine-op short B1 profile")
    direct_launch = (args.eco is None and args.max_seqs == 8) or any(getattr(args, key) for key in KIT)
    if direct_launch and os.environ.get("TASK_QUEUE_ENABLE") != "0":
        parser.error("set TASK_QUEUE_ENABLE=0 for eight-slot TP2 or native decode kernels")
    return args


def main():
    args = arguments()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                      VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    os.environ.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/vllm_ascend/_310p/models"))
    import torch_npu  # Register the NPU backend before vLLM selects a device.
    from vllm import SamplingParams
    from qwen4.engine_config import STOP_IDS, offline_engine

    with offline_engine(args.source, args.banks, eco=args.eco, extension=args.extension,
                        capacity=args.capacity, max_seqs=args.max_seqs, mtp=args.mtp, kv_int8=args.kv_int8,
                        packed_prefill=args.packed_prefill, pack_shared=args.pack_shared, fuse_shared=args.fuse_shared,
                        merge_dir=args.merge_dir, hc_dir=args.hc_dir,
                        gdn_dir=args.gdn_dir, vector_dir=args.vector_dir, gate_dir=args.gdn_gate_dir,
                        join_projections=args.join_projections, pages_dir=args.qsa_pages_dir,
                        route_dir=args.route_dir, router_dir=args.router_dir, scale_dir=args.scale_dir) as engine:
        requests = []
        for index, prompt in enumerate(args.prompts):
            tokens = engine.get_tokenizer().apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
                reasoning_effort="off", tokenize=True, return_dict=False)
            if args.w4_8k and len(tokens) > 8192:
                raise SystemExit("input including chat template exceeds 8192 tokens")
            if len(tokens) + args.max_tokens > args.capacity:
                raise SystemExit(f"prompt {index+1} plus the output budget exceeds capacity")
            requests.append(dict(prompt_token_ids=list(tokens)))
        params = SamplingParams(temperature=0, max_tokens=args.max_tokens, stop_token_ids=list(STOP_IDS))
        replies = engine.generate(requests, params, use_tqdm=False)
        if len(replies) != len(requests) or any(
                not r.finished or r.outputs[0].finish_reason not in ("length", "stop") for r in replies):
            raise RuntimeError("incomplete vLLM response")
        answers = [r.outputs[0].text for r in replies]
        print(answers[0] if len(answers) == 1 else json.dumps(answers, ensure_ascii=False))


if __name__ == "__main__":
    main()

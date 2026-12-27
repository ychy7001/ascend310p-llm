#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the 310P N16/G128 expert cache directly from pinned Eco-Tech W4A8."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
import sys

from safetensors import safe_open
from safetensors.torch import save_file
import torch

import convert_qwen4_eco as eco

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/vllm_ascend/models"))
from qwen4_exp.w4a8_int4 import pack_native_metadata, pack_native_weight


def build_layer(job):
    source, dest, layer, count, files = job
    banks = {}
    for name, rows, cols in (("gate_up_proj", 1024, 2048), ("down_proj", 2048, 512)):
        banks[name + ".weight"] = torch.empty(count, rows, cols // 2, dtype=torch.int8)
        for field in ("weight_scale", "weight_offset", "weight_sum"):
            banks[name + "." + field] = torch.empty(count, rows, cols // 128, dtype=torch.float16)
    with ExitStack() as stack:
        opened = {}
        for expert in range(count):
            for projection, (rows, _, _) in eco.SHAPES.items():
                key = f"{eco.prefix(layer)}{expert}.{projection}"
                name = files[key]
                if name not in opened:
                    opened[name] = stack.enter_context(safe_open(source / name, framework="pt"))
                raw = [opened[name].get_tensor(f"{key}.{field}") for field in eco.FIELDS]
                packed, scale, offset = eco.repack(projection, *raw)
                weight, sums = pack_native_weight(packed)
                bank = "down_proj" if projection == "down_proj" else "gate_up_proj"
                lo = rows if projection == "up_proj" else 0
                slot = (expert, slice(lo, lo + rows))
                banks[bank + ".weight"][slot].copy_(weight)
                banks[bank + ".weight_sum"][slot].copy_(sums)
                banks[bank + ".weight_scale"][slot].copy_(pack_native_metadata(scale))
                banks[bank + ".weight_offset"][slot].copy_(pack_native_metadata(offset))
    path = dest / f"{layer:02d}.safetensors"
    save_file(banks, path)
    return path.name, eco.digest(path)


def main():
    args, source, dest = eco.arguments(__doc__)
    layers, index_sha = eco.inventory(source)
    dest.mkdir(parents=True, exist_ok=False)
    jobs = [(source, dest, i, args.experts, layers[i]) for i in args.layers]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        files = dict(pool.map(build_layer, jobs))
    complete = len(files) == 40 and args.experts == 256
    meta = dict(files=files, source_index=index_sha, revision=eco.REVISION, source_checksums_sha256=eco.digest(eco.HASHES),
                packing="N16_G128", requantized=False, experts_per_layer=args.experts)
    pending = dest / "manifest.partial"
    pending.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    pending.rename(dest / ("manifest.json" if complete else "diagnostic.json"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Repack Eco-Tech Qwen4 W4A8 routed experts for 310P without requantization."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
import time

from safetensors import safe_open
import torch

from qwen4_expert_io import (arguments, check_pack, digest, pack_signed, prefix,
                            write_block, write_manifest)

REVISION = "2b3c63170839dd188025a5aaf96d73336fde2e49"
HASHES = Path(__file__).with_name("qwen4_eco_2b3c6317.sha256")
INDEX = "quant_model_weights.safetensors.index.json"
# Logical N, K, number of scale_bias partitions along K.
SHAPES = {"gate_proj": (512, 2048, 1), "up_proj": (512, 2048, 1),
          "down_proj": (2048, 512, 16)}
FIELDS = ("weight", "weight_scale", "weight_offset", "scale_bias")


def inventory(source):
    expected = {name: sha for sha, name in
                (line.split("  ", 1) for line in HASHES.read_text().splitlines())}

    def verify(name):
        if name not in expected or digest(source / name) != expected[name]:
            raise ValueError(f"SHA256 mismatch: {name}")

    verify(INDEX)
    index = json.loads((source / INDEX).read_text())["weight_map"]
    layers = []
    for layer in range(40):
        files = {}
        for expert in range(256):
            for proj in SHAPES:
                key = f"{prefix(layer)}{expert}.{proj}"
                shards = {index[f"{key}.{field}"] for field in FIELDS}
                if len(shards) != 1:
                    raise ValueError(f"split projection: {key}")
                files[key] = shards.pop()
        layers.append(files)
    for name in sorted({shard for files in layers for shard in files.values()}):
        verify(name)
    return layers, expected[INDEX]


def repack(proj, weight, scale, offset, bias):
    n, k, parts = SHAPES[proj]
    if (weight.dtype != torch.int8 or weight.shape != (n // 2, k)
            or scale.shape != (n, 1) or offset.shape != (n, 1) or bias.shape != (n, parts)
            or any(t.dtype != torch.float32 for t in (scale, offset, bias))):
        raise ValueError("invalid Eco-Tech tensor geometry or dtype")
    if (offset.count_nonzero() or not (scale.isfinite() & (scale > 0)).all()
            or not torch.equal(scale.half().float(), scale)):
        raise ValueError("nonzero offset or scale not exactly representable as positive FP16")

    # Source pairs output rows, whereas the native loader pairs K columns.
    q = torch.stack(((weight << 4) >> 4, weight >> 4), dim=1).reshape(n, k)
    if not torch.equal((q[::2] & 15) | (q[1::2] << 4), weight):
        raise ValueError("source nibble round trip")
    # Native G128 sums replace this correction; never add it a second time.
    sums = q.view(n, parts, -1).sum(-1)
    if not torch.equal(8 * sums.double() * scale.double(), bias.double()):
        raise ValueError("scale_bias does not match signed weights")
    packed = pack_signed(q)
    check_pack(q, packed)
    scales = scale.half().expand(n, k // 128).contiguous()
    return packed, scales, torch.zeros_like(scales)


def convert_layer(job):
    source, dest, layer, count, files = job
    records = []
    with ExitStack() as stack:
        opened = {}
        for start in range(0, count, 8):
            stop = min(start + 8, count)
            result = {}
            for expert in range(start, stop):
                for proj in SHAPES:
                    key = f"{prefix(layer)}{expert}.{proj}"
                    name = files[key]
                    if name not in opened:
                        opened[name] = stack.enter_context(safe_open(source / name, framework="pt"))
                    raw = [opened[name].get_tensor(f"{key}.{field}") for field in FIELDS]
                    try:
                        values = repack(proj, *raw)
                    except ValueError as exc:
                        raise ValueError(f"{key}: {exc}") from exc
                    for field, value in zip(FIELDS[:3], values, strict=True):
                        result[f"{key}.{field}"] = value
            records.append(write_block(dest, layer, start, stop, result))
    return records


def main():
    args, source, dest = arguments(__doc__)
    start = time.monotonic()
    layers, index_sha = inventory(source)
    dest.mkdir(parents=True, exist_ok=False)
    jobs = [(source, dest, layer, args.experts, layers[layer]) for layer in args.layers]
    records = []
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for blocks in pool.map(convert_layer, jobs):
            records.extend(blocks)
            print(f"layer {blocks[0]['layer']}: {len(blocks)} blocks verified", flush=True)
    write_manifest(args, dest, records, start, source_index_sha256=index_sha,
                   source_model="Eco-Tech/Qwen4-35B-A3B-w4a8", source_revision=REVISION,
                   source_checksums_sha256=digest(HASHES), requantized=False,
                   adapter_sha256=digest(Path(__file__)))


if __name__ == "__main__":
    main()

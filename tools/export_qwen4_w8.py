#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
"""Export the text portion of the Qwen4 BF16 checkpoint to W8A8 on CPU."""

import argparse
import hashlib
import json
import math
import re
import resource
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


LANGUAGE = "model.language_model."
CHUNK_ELEMENTS = 4 * 1024**2
RSS_LIMIT_KIB = 8 * 1024**2
FREE_BYTES = 20 * 1024**3
SOURCE_REVISION = "04cbdb17f3178938b2528c7056c7115056fa285c"
SCALE_SUFFIX = "_scale"
# Keep the w8a8_loader.py constants verbatim without importing its device backend.
TRUNC10_Q0_LIMIT = 1 / 254 + 2.0 ** -10 + 2e-6
QUANTIZATION = {
    "formula_version": "symmetric-per-output-channel-int8-v1-scale-trunc10",
    "weight_scale": "trunc10(row_max_abs / 127) for nonzero rows",
    "quantizer": "original INT8 bytes: clamp(round_to_nearest_even(W / original_scale), -127, 127)",
    "rounding": "torch.round; round-to-nearest-even",
    "zero_row": "scale=1.0, q=0",
    "q0_row_limit": TRUNC10_Q0_LIMIT,
    "scale_suffix": SCALE_SUFFIX,
}
LAYER_NAME = re.compile(r"model\.language_model\.layers\.(\d+)\.(.+)")
PLE_TABLE = re.compile(r"1\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight")
PACKED_SHAPES = {
    "gate_up_proj": (256, 1024, 2048),
    "down_proj": (256, 2048, 512),
}
QUANTIZED = {
    **{f"mlp.experts.{name}": name for name in PACKED_SHAPES},
    **{f"mlp.shared_expert.{p}_proj.weight": "shared_expert" for p in ("gate", "up", "down")},
    **{f"linear_attn.{p}.weight": "linear_attn" for p in
       ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z", "out_proj")},
    **{f"self_attn.{p}_proj.weight": "self_attn" for p in ("q", "k", "v", "o")},
    "self_attn.indexer.index_qk_proj.weight": "self_attn",
}


@dataclass(frozen=True)
class Tensor:
    name: str
    shard: str
    offset: int
    bytes: int
    dtype: str
    shape: tuple
    classification: str
    category: str
    layer: int | None


def classify(name):
    if name.startswith("model.visual."):
        return "excluded", "visual", None
    if name.startswith("mtp."):
        return "excluded", "mtp", None
    ple = PLE_TABLE.fullmatch(name.removeprefix(LANGUAGE + "layers."))
    if ple and name.startswith(LANGUAGE + "layers.") and 0 <= int(ple[1]) < 128:
        return "excluded", "ple_table", 1
    if layer := LAYER_NAME.fullmatch(name):
        index, suffix = int(layer[1]), layer[2]
        if not 0 <= index < 40:
            raise ValueError(f"unexpected layer in {name}")
        if suffix in QUANTIZED:
            return "quantized", QUANTIZED[suffix], index
        return "preserved", suffix.split(".", 1)[0], index
    if name.startswith(LANGUAGE) or name == "lm_head.weight":
        return "preserved", name.removeprefix(LANGUAGE).split(".", 1)[0], None
    raise ValueError(f"unclassified tensor: {name}")


def scan(source):
    shards = sorted(source.glob("*.safetensors"))
    if len(shards) != 33:
        raise ValueError(f"found {len(shards)} safetensors, expected 33")
    tensors = {}
    for shard in shards:
        with shard.open("rb") as stream:
            header_size = int.from_bytes(stream.read(8), "little")
            if not 0 < header_size <= 100_000_000:
                raise ValueError(f"invalid header length in {shard.name}")
            header = json.loads(stream.read(header_size))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise ValueError(f"duplicate source tensor: {name}")
            classification, category, layer = classify(name)
            begin, end = entry["data_offsets"]
            shape = tuple(entry["shape"])
            dtype = entry["dtype"]
            if classification == "quantized" and (
                dtype != "BF16" or shape != PACKED_SHAPES.get(category, shape)
                or (category not in PACKED_SHAPES and len(shape) != 2)
                or end - begin != 2 * math.prod(shape)
            ):
                raise ValueError(f"unexpected quantization input: {name} {dtype} {shape} {end - begin} B")
            tensors[name] = Tensor(name, shard.name, 8 + header_size + begin, end - begin,
                                   dtype, shape, classification, category, layer)
    return tensors


def summarize(tensors):
    counts = defaultdict(lambda: dict(tensors=0, source_bytes=0, int8_bytes=0, scale_bytes=0))
    for tensor in tensors.values():
        for group in ("total", tensor.classification, f"{tensor.classification}/{tensor.category}"):
            row = counts[group]
            row["tensors"] += 1
            row["source_bytes"] += tensor.bytes
            if tensor.classification == "quantized":
                row["int8_bytes"] += math.prod(tensor.shape)
                row["scale_bytes"] += 4 * math.prod(tensor.shape[:-1])
    return dict(sorted(counts.items()))


def assert_inventory(tensors, summary):
    expected = {
        "total": {"tensors": 1466, "source_bytes": 113_646_523_896},
        "quantized": {"tensors": 400, "source_bytes": 67_268_771_840,
                      "int8_bytes": 33_634_385_920, "scale_bytes": 128_524_800},
    }
    for group, fields in expected.items():
        for field, value in fields.items():
            actual = summary[group][field]
            if actual != value:
                raise ValueError(f"{group} {field}: got {actual:,}, expected {value:,}, delta {actual - value:+,}")
    layers = [{t.category for t in tensors.values() if t.layer == layer and t.classification == "quantized"}
              for layer in range(40)]
    if sum("linear_attn" in layer for layer in layers) != 30 or sum("self_attn" in layer for layer in layers) != 10:
        raise ValueError("expected 30 linear-attention and 10 self-attention layers")


def checked_rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak >= RSS_LIMIT_KIB:
        raise RuntimeError(f"peak RSS {peak} KiB reached the {RSS_LIMIT_KIB} KiB limit")
    return peak


def quantize(weight):
    import torch

    wf = weight.float()
    row_amax = wf.abs().amax(dim=-1)
    zero = row_amax == 0
    # Truncate the lower 13 bits of the FP32 significand before rounding codes.
    scale = ((row_amax / 127.0).contiguous().view(torch.int32) & -8192).view(torch.float32)
    scale = torch.where(zero, torch.ones_like(scale), scale).to(torch.float32)
    q = (wf / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q), q)
    return q.contiguous(), scale.contiguous()


def chunk_ranges(shape):
    step = max(1, CHUNK_ELEMENTS // math.prod(shape[1:]))
    for start in range(0, shape[0], step):
        yield start, min(start + step, shape[0])


def source_chunks(source, tensor, ranges):
    from safetensors import safe_open

    with safe_open(source / tensor.shard, framework="pt", device="cpu") as shard:
        lookup = shard.get_slice(tensor.name)
        for start, stop in ranges:
            yield start, lookup[start:stop]


def groups_for_export(tensors):
    groups = {f"layer-{layer:02d}.safetensors": [] for layer in range(40)}
    groups["non-layer.safetensors"] = []
    for tensor in sorted(tensors.values(), key=lambda t: t.name):
        if tensor.classification != "excluded":
            path = "non-layer.safetensors" if tensor.layer is None else f"layer-{tensor.layer:02d}.safetensors"
            groups[path].append(tensor)
    return groups


def output_header(tensors):
    header = {}
    offset = 0
    for tensor in tensors:
        if tensor.classification == "preserved":
            entries = [(tensor.name, tensor.dtype, tensor.shape, tensor.bytes)]
        else:
            entries = [(tensor.name, "I8", tensor.shape, math.prod(tensor.shape)),
                       (tensor.name + SCALE_SUFFIX, "F32", tensor.shape[:-1], 4 * math.prod(tensor.shape[:-1]))]
        for name, dtype, shape, size in entries:
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
            offset += size
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw += b" " * (-len(raw) % 8)
    return header, len(raw).to_bytes(8, "little") + raw, offset


def check_disk(path, write_bytes):
    free = shutil.disk_usage(path).free
    if free - write_bytes < FREE_BYTES:
        raise RuntimeError(f"{path}: {free:,} B free, need {write_bytes:,} B plus the 20 GiB reserve")
    return free


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_preserved(source, tensor, stream):
    with (source / tensor.shard).open("rb") as weight:
        weight.seek(tensor.offset)
        remaining = tensor.bytes
        while remaining:
            block = weight.read(min(CHUNK_ELEMENTS, remaining))
            if not block:
                raise EOFError(f"{tensor.name}: source ended with {remaining} B remaining")
            stream.write(block)
            remaining -= len(block)
            checked_rss()


def write_quantized(source, tensor, stream, header, payload):
    scale_offset = payload + header[tensor.name + SCALE_SUFFIX]["data_offsets"][0]
    weight_offset = payload + header[tensor.name]["data_offsets"][0]
    codes_per_slice = math.prod(tensor.shape[1:])
    scale_bytes_per_slice = 4 * math.prod(tensor.shape[1:-1])
    # Write the codes and scales to their own contiguous regions as rows arrive.
    for start, weight in source_chunks(source, tensor, chunk_ranges(tensor.shape)):
        codes, scale = quantize(weight)
        stream.seek(weight_offset + start * codes_per_slice)
        stream.write(memoryview(codes.numpy()).cast("B"))
        stream.seek(scale_offset + start * scale_bytes_per_slice)
        stream.write(memoryview(scale.numpy()).cast("B"))
        checked_rss()


def write_safetensors(source, path, tensors):
    header, prefix, payload_bytes = output_header(tensors)
    free = check_disk(path.parent, len(prefix) + payload_bytes)
    part = path.with_suffix(path.suffix + ".part")
    stream = part.open("xb")
    try:
        with stream:
            stream.write(prefix)
            for tensor in tensors:
                if tensor.classification == "preserved":
                    stream.seek(len(prefix) + header[tensor.name]["data_offsets"][0])
                    copy_preserved(source, tensor, stream)
                else:
                    write_quantized(source, tensor, stream, header, len(prefix))
        record = dict(path=path.name, bytes=part.stat().st_size, sha256=sha256(part))
        part.rename(path)
    finally:
        part.unlink(missing_ok=True)
    print(json.dumps({**record, "free_before_bytes": free, "peak_rss_kib": checked_rss()}), flush=True)
    return record, header


def export(source, output, tensors):
    began = time.monotonic()
    if any(output.iterdir()):
        raise ValueError(f"export directory must be empty: {output}")
    manifest = dict(source_revision=SOURCE_REVISION, quantization=QUANTIZATION, files=[], tensors={}, excluded=[])
    for name, group in groups_for_export(tensors).items():
        record, header = write_safetensors(source, output / name, group)
        manifest["files"].append(record)
        for tensor in group:
            entry = header[tensor.name]
            manifest["tensors"][tensor.name] = dict(path=name, classification=tensor.classification,
                                                    dtype=entry["dtype"], shape=entry["shape"])
            if tensor.classification == "quantized":
                key = tensor.name + SCALE_SUFFIX
                manifest["tensors"][key] = dict(path=name, classification="scale", dtype="F32", shape=header[key]["shape"])
    for tensor in sorted(tensors.values(), key=lambda t: t.name):
        if tensor.classification == "excluded":
            manifest["excluded"].append(dict(name=tensor.name, classification="excluded", dtype=tensor.dtype,
                                             shape=tensor.shape, bytes=tensor.bytes))
    contents = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    check_disk(output, len(contents))
    part = output / "manifest.json.part"
    stream = part.open("xb")
    try:
        with stream:
            stream.write(contents)
        part.rename(output / "manifest.json")
    finally:
        part.unlink(missing_ok=True)
    print(json.dumps(dict(files=len(manifest["files"]) + 1,
                          bytes=sum(record["bytes"] for record in manifest["files"]) + len(contents),
                          free_after_bytes=shutil.disk_usage(output).free, seconds=time.monotonic() - began,
                          peak_rss_kib=checked_rss())), flush=True)


MANIFEST_SHA = "c537132e5c4b80dbf1f908db6a1a0013710f672303b6ede5e8773d51f7227a24"


def verify_export(root):
    path = root / "manifest.json"
    if sha256(path) != MANIFEST_SHA:
        raise ValueError("not the pinned 310P W8 manifest")
    for item in json.loads(path.read_text())["files"]:
        shard = root / item["path"]
        if shard.stat().st_size != item["bytes"] or sha256(shard) != item["sha256"]:
            raise ValueError(f"W8 shard mismatch: {shard.name}")
    print("Verified 41 W8 shards and manifest", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("banks", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="pinned BF16 checkpoint to export")
    mode.add_argument("--verify", action="store_true", help="check an existing export")
    args = parser.parse_args()
    if args.source:
        source = args.source
        for line in Path(__file__).with_name("qwen4_bf16.sha256").read_text().splitlines():
            expected, name = line.split()
            if sha256(source / name) != expected:
                raise ValueError(f"BF16 source mismatch: {name}")
        tensors = scan(source)
        assert_inventory(tensors, summarize(tensors))
        args.banks.mkdir(parents=True, exist_ok=True)
        export(source, args.banks, tensors)
    verify_export(args.banks)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Shared CPU-only Qwen4 expert packing and sidecar I/O. No quantizer imports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

NATIVE = Path(__file__).resolve().parents[1] / "runtime/vllm_ascend/models"
sys.path.insert(0, str(NATIVE))
from qwen4_exp.w4a8_int4 import pack_native_weight, pack_nibbles


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prefix(layer):
    return f"model.language_model.layers.{layer}.mlp.experts."


def pack_signed(q):
    """Pair adjacent K columns, low nibble first, with signed INT4 codes."""
    if q.dtype != torch.int8 or q.ndim != 2 or not q.numel() or q.shape[1] % 2:
        raise ValueError("expected a nonempty INT8 matrix with even K")
    if q.min() < -8 or q.max() > 7:
        raise ValueError("code outside signed INT4 range")
    return pack_nibbles(q).contiguous()


def check_pack(q, packed):
    """Decode the actual N16/G128 tile order independently of the packer."""
    n, k = q.shape
    native, sums = pack_native_weight(packed)
    restored = native.reshape(n // 16, k // 128, 2, 16, 32).movedim(3, 1).reshape(n, k // 2)
    if not torch.equal((restored << 4) >> 4, q[:, ::2]) or not torch.equal(restored >> 4, q[:, 1::2]):
        raise ValueError("native INT4 round trip")
    expected = q.view(n, -1, 128).sum(-1).half()
    if not torch.equal(sums.view(n // 16, -1, 16).transpose(1, 2).reshape_as(expected), expected):
        raise ValueError("native G128 sums")


def write_block(dest, layer, start, stop, result):
    path = dest / f"L{layer:02d}-E{start:03d}-{stop:03d}.safetensors"
    temp = path.with_suffix(".partial")
    save_file(result, str(temp), metadata={"format": "qwen36_modelslim_ssz_w4a8_v1"})
    with safe_open(temp, framework="pt") as f:
        if set(f.keys()) != set(result) or len(result) != (stop - start) * 9:
            raise ValueError("incomplete expert block")
        for key, expected in result.items():
            actual = f.get_tensor(key)
            if actual.dtype != expected.dtype or not torch.equal(actual, expected):
                raise ValueError(key)
    temp.rename(path)
    return dict(file=path.name, sha256=digest(path), layer=layer, start=start, stop=stop,
                bytes=path.stat().st_size)


def arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=range(40), default=list(range(40)))
    parser.add_argument("--experts", type=int, default=256, help="first N per layer; <256 is diagnostic")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if len(set(args.layers)) != len(args.layers) or not 1 <= args.experts <= 256 or not 1 <= args.workers <= 16:
        parser.error("use distinct layers, 1..256 experts and 1..16 workers")
    source, dest = args.source.resolve(), args.output.resolve()
    if dest == source or source in dest.parents:
        parser.error("choose a new output directory outside the source checkpoint")
    return args, source, dest


def write_manifest(args, dest, records, start, **provenance):
    complete = len(args.layers) == 40 and args.experts == 256
    meta = dict(scope="routed_experts_only", complete=complete, includes_mtp=False,
                expert_count=len(args.layers) * args.experts, files=records,
                format="qwen36_modelslim_ssz_w4a8_v1", bits=4, symmetric=True,
                backend="cube_310_int4_a8_modelslim", activation_quantization="int8_per_token",
                scale_layout="per_output_channel_repeated_g128", group_size=128,
                packing="signed_int4_low_nibble_first_in_axis", scale_dtype="float16", offset_dtype="float16",
                **provenance,
                torch_version=str(torch.__version__), workers=args.workers, seconds=time.monotonic() - start)
    pending = dest / "manifest.partial"
    pending.write_text(json.dumps(meta, indent=2) + "\n")
    pending.rename(dest / ("experts.json" if complete else "diagnostic.json"))

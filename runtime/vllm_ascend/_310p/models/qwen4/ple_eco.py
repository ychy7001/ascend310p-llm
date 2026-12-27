# SPDX-License-Identifier: Apache-2.0
"""CPU row lookup for Eco-Tech Qwen4 INT8 PLE tables; no dense BF16 copy."""
from contextlib import ExitStack
import json
import mmap
from pathlib import Path

import torch

from .ple_mmap import DEFAULT_TENSOR_NAME, hint_row, read_safetensors_header


class EcoPleEmbedding:
    """Demand-paged signed codes with one FP32 scale per 32 columns."""

    def __init__(self, checkpoint_dir, num_embeddings, split_ngram_parts=128):
        if num_embeddings <= 0 or not 0 < split_ngram_parts <= num_embeddings:
            raise ValueError("invalid PLE geometry")
        root = Path(checkpoint_dir)
        index = root / "quant_model_weights.safetensors.index.json"
        files = json.loads(index.read_text())["weight_map"]
        self.count = num_embeddings
        self.stride = (num_embeddings + split_ngram_parts - 1) // split_ngram_parts
        self._parts = []
        regions = {}

        def field(name, rows, dtype, columns, width):
            filename = files[name]
            if Path(filename).name != filename:
                raise ValueError("invalid PLE shard path")
            if filename not in regions:
                path = root / filename
                header, base = read_safetensors_header(path)
                with path.open("rb") as f:
                    region = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
                region.madvise(mmap.MADV_RANDOM)
                regions[filename] = region, header, base
            region, header, base = regions[filename]
            entry = header[name]
            lo, hi = entry["data_offsets"]
            if (entry["dtype"] != dtype or entry["shape"] != [rows, columns]
                    or lo < 0 or hi - lo != rows * width or base + hi > len(region)):
                raise ValueError(f"invalid PLE payload: {name}")
            return region, base + lo

        # Weight and scale may belong to different files. Map each file once.
        with ExitStack() as stack:
            for part in range(split_ngram_parts):
                rows = min(self.stride, num_embeddings - part * self.stride)
                name = DEFAULT_TENSOR_NAME.format(shard=part)
                weight = field(name, rows, "I8", 128, 128)
                scale = field(name.removesuffix(".weight") + ".scale", rows, "F32", 4, 16)
                self._parts.append((weight, scale))
            self._stack = stack.pop_all()

    def lookup_rows(self, ids, *, prefetch=False):
        """Return owned FP32 values of shape [*ids.shape,128] in input order."""
        if not self._parts:
            raise RuntimeError("PLE table is closed")
        if ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected CPU integer PLE ids")
        if not ids.numel():
            return torch.empty((*ids.shape, 128), dtype=torch.float32)
        codes, scales = bytearray(), bytearray()
        rows = ids.flatten().tolist()
        for first in range(0, len(rows), 256):
            spans = []
            for row in rows[first:first+256]:
                if not 0 <= row < self.count:
                    raise IndexError(row)
                part, local = divmod(row, self.stride)
                (w, start), (s, base) = self._parts[part]
                start += local * 128
                base += local * 16
                if prefetch:
                    hint_row(w, start, 128)
                    hint_row(s, base, 16)
                spans.append((w, start, s, base))
            for w, start, s, base in spans:
                codes.extend(w[start:start + 128])
                scales.extend(s[base:base + 16])
        q = torch.frombuffer(codes, dtype=torch.int8).view(-1, 4, 32)
        scale = torch.frombuffer(scales, dtype=torch.float32).view(-1, 4, 1)
        if not (scale.isfinite() & (scale >= 0)).all():
            raise ValueError("invalid PLE scale")
        return (q * scale).reshape(*ids.shape, 128)

    def lookup_row(self, row):
        """BF16 bytes for the CPU text adapter's existing single-row contract."""
        if type(row) is not int:
            raise TypeError("expected integer PLE row")
        value = self.lookup_rows(torch.tensor([row])).bfloat16()
        return bytes(value.view(torch.uint8).flatten().tolist())

    def close(self):
        self._parts.clear()
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

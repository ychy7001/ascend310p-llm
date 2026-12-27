# SPDX-License-Identifier: Apache-2.0
"""Read-only, demand-paged access to Qwen4 BF16 PLE checkpoint shards."""

from __future__ import annotations

import json
import mmap
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .loader_contract import Qwen4PleHashMetadata

DEFAULT_INDEX_FILENAME = "model.safetensors.index.json"
DEFAULT_TENSOR_NAME = (
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
)


class PleNgramMissError(ValueError):
    """Raised when the caller supplies no row ID for an n-gram lookup."""


class PleShardUnavailableError(LookupError):
    """Raised when a valid PLE row resolves to an unavailable checkpoint shard."""


@dataclass
class _MappedShard:
    file: BinaryIO
    mapping: mmap.mmap
    prefix_bytes: int
    rows: int
    tensor_name: str


def read_safetensors_header(path: str | Path) -> tuple[dict, int]:
    """Read a safetensors header and return it with the absolute data start."""
    with Path(path).open("rb") as handle:
        length_bytes = handle.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        header_length = struct.unpack("<Q", length_bytes)[0]
        raw_header = handle.read(header_length)
        if len(raw_header) != header_length:
            raise ValueError(f"truncated safetensors header: {path}")
    return json.loads(raw_header), 8 + header_length


def qwen4_ngram_row_ids(
    token_window: tuple[int, ...] | list[int], metadata: Qwen4PleHashMetadata
) -> tuple[int, ...]:
    """Return Qwen4's concatenated 2-gram..N-gram hashed table row IDs.

    ``token_window`` is ordered as current token, previous token, then older
    context, matching the model's shifted-token inputs. The model pads absent
    context with EOS before hashing; this function does not invent padding.
    """
    if len(token_window) != metadata.ngram_size:
        raise ValueError(
            f"expected {metadata.ngram_size} token IDs, got {len(token_window)}"
        )
    expected_heads = (metadata.ngram_size - 1) * metadata.heads_per_ngram
    if len(metadata.vocab_sizes) != expected_heads or len(metadata.offsets) != expected_heads:
        raise ValueError("PLE hash metadata head arrays do not match ngram geometry")

    def as_int64(value: int) -> int:
        value &= (1 << 64) - 1
        return value - (1 << 64) if value >= (1 << 63) else value

    ids: list[int] = []
    for ngram_order in range(2, metadata.ngram_size + 1):
        head_start = (ngram_order - 2) * metadata.heads_per_ngram
        for local_head in range(metadata.heads_per_ngram):
            mixed = as_int64(token_window[0] * metadata.multipliers[0])
            for position in range(1, ngram_order):
                mixed = as_int64(
                    mixed ^ as_int64(token_window[position] * metadata.multipliers[position])
                )
            head = head_start + local_head
            ids.append(mixed % metadata.vocab_sizes[head] + metadata.offsets[head])
    return tuple(ids)


def hint_row(mapping, start, width):
    """Ask the kernel for only the pages touched by this row. Reads remain authoritative."""
    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
        offset = start - start % mmap.PAGESIZE
        try:
            mapping.madvise(mmap.MADV_WILLNEED, offset, start + width - offset)
        except OSError:
            # An unsupported advisory request is not a missing PLE row.
            pass


class LazyPleEmbedding:
    """Map a PLE shard on first row access and retain it until ``close``.

    Rows are returned as copied BF16 bytes, not as a dense host tensor or a
    view whose lifetime could keep an mmap alive. A missing/invalid row raises;
    zero rows are never substituted.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        num_embeddings: int,
        embedding_dim: int = 128,
        split_ngram_parts: int = 128,
        index_filename: str = DEFAULT_INDEX_FILENAME,
        tensor_name: str = DEFAULT_TENSOR_NAME,
        *,
        random_access: bool = False,
    ) -> None:
        if num_embeddings <= 0 or embedding_dim <= 0 or split_ngram_parts <= 0:
            raise ValueError("PLE geometry values must be positive")
        self.checkpoint_dir = Path(checkpoint_dir)
        self.index_path = self.checkpoint_dir / index_filename
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.split_ngram_parts = int(split_ngram_parts)
        self.rows_per_shard = math.ceil(self.num_embeddings / self.split_ngram_parts)
        self.tensor_name = tensor_name
        self.random_access = random_access
        self._weight_map: dict[str, str] | None = None
        self._mapped: dict[int, _MappedShard] = {}
        self._closed = False

    @property
    def mapped_shards(self) -> tuple[int, ...]:
        return tuple(sorted(self._mapped))

    @property
    def mapped_bytes(self) -> int:
        return sum(len(shard.mapping) for shard in self._mapped.values())

    def _load_weight_map(self) -> dict[str, str]:
        if self._weight_map is None:
            with self.index_path.open("r", encoding="utf-8") as handle:
                self._weight_map = dict(json.load(handle)["weight_map"])
        return self._weight_map

    def _map_shard(self, shard_index: int) -> _MappedShard:
        cached = self._mapped.get(shard_index)
        if cached is not None:
            return cached
        name = self.tensor_name.format(shard=shard_index)
        filename = self._load_weight_map().get(name)
        if filename is None:
            raise PleShardUnavailableError(f"PLE shard tensor is absent from index: {name}")

        path = self.checkpoint_dir / filename
        try:
            handle = path.open("rb")
        except FileNotFoundError as error:
            raise PleShardUnavailableError(
                f"PLE shard {shard_index} requires unavailable file {path}"
            ) from error

        mapping: mmap.mmap | None = None
        try:
            header, data_start = read_safetensors_header(path)
            entry = header.get(name)
            if entry is None:
                raise PleShardUnavailableError(
                    f"safetensors header in {path} lacks PLE tensor {name}"
                )
            rows, columns = (int(value) for value in entry["shape"])
            expected_rows = min(
                self.rows_per_shard,
                self.num_embeddings - shard_index * self.rows_per_shard,
            )
            if rows != expected_rows or columns != self.embedding_dim:
                raise ValueError(
                    f"PLE shard {shard_index} has shape {(rows, columns)}, "
                    f"expected {(expected_rows, self.embedding_dim)}"
                )
            if entry["dtype"] != "BF16":
                raise ValueError(
                    f"PLE shard {shard_index} has dtype {entry['dtype']}, expected BF16"
                )
            start, end = (int(value) for value in entry["data_offsets"])
            row_bytes = self.embedding_dim * 2
            if end - start != rows * row_bytes:
                raise ValueError(f"PLE shard {shard_index} byte size disagrees with shape")

            absolute_start = data_start + start
            aligned_start = absolute_start - absolute_start % mmap.ALLOCATIONGRANULARITY
            prefix_bytes = absolute_start - aligned_start
            mapping = mmap.mmap(
                handle.fileno(),
                prefix_bytes + rows * row_bytes,
                access=mmap.ACCESS_READ,
                offset=aligned_start,
            )
            if self.random_access and hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                mapping.madvise(mmap.MADV_RANDOM)
            mapped = _MappedShard(handle, mapping, prefix_bytes, rows, name)
            self._mapped[shard_index] = mapped
            return mapped
        except BaseException:
            if mapping is not None:
                mapping.close()
            handle.close()
            raise

    def _locate(self, row_id: int | None) -> tuple[mmap.mmap, int]:
        if self._closed:
            raise RuntimeError("PLE mmap store is closed")
        if row_id is None:
            raise PleNgramMissError("PLE lookup has no n-gram row ID")
        if not isinstance(row_id, int):
            raise TypeError("PLE row ID must be an integer")
        if row_id < 0 or row_id >= self.num_embeddings:
            raise IndexError(f"PLE row ID {row_id} is outside [0, {self.num_embeddings})")

        shard_index, local_row = divmod(row_id, self.rows_per_shard)
        shard = self._map_shard(shard_index)
        if local_row >= shard.rows:
            raise IndexError(
                f"PLE row ID {row_id} resolves past shard {shard_index} ({shard.rows} rows)"
            )
        row_bytes = self.embedding_dim * 2
        start = shard.prefix_bytes + local_row * row_bytes
        return shard.mapping, start

    def lookup_row(self, row_id: int | None) -> bytes:
        region, start = self._locate(row_id)
        return region[start : start + self.embedding_dim * 2]

    def lookup_rows(self, ids, *, prefetch=False):
        """Return owned BF16 rows; submit the entire decode read set before touching it."""
        import torch

        if self._closed:
            raise RuntimeError("PLE mmap store is closed")
        if ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected CPU integer PLE ids")
        if not ids.numel():
            return torch.empty((*ids.shape, self.embedding_dim), dtype=torch.bfloat16)
        width = self.embedding_dim * 2
        data = bytearray()
        # Long-lived tuples for every prompt row can trigger a full Python
        # GC on a memory-constrained worker. Bound their live count per wave.
        rows = ids.flatten().tolist()
        for first in range(0, len(rows), 256):
            spans = [self._locate(row) for row in rows[first:first+256]]
            if prefetch:
                for region, start in spans:
                    hint_row(region, start, width)
            for region, start in spans:
                data.extend(region[start:start + width])
            spans.clear()
        return torch.frombuffer(data, dtype=torch.bfloat16).view(*ids.shape, self.embedding_dim)

    def close(self) -> None:
        if self._closed:
            return
        failures: list[BaseException] = []
        for shard in self._mapped.values():
            try:
                shard.mapping.close()
            except BaseException as error:
                failures.append(error)
            finally:
                try:
                    shard.file.close()
                except BaseException as error:
                    failures.append(error)
        self._mapped.clear()
        self._weight_map = None
        self._closed = True
        if failures:
            raise failures[0]

    def __enter__(self) -> LazyPleEmbedding:
        if self._closed:
            raise RuntimeError("PLE mmap store is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

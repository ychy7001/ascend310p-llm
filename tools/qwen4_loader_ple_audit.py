#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU audit of one verified Qwen4 safetensors shard and lazy PLE reads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import random
import re
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))

from vllm_ascend._310p.models.qwen4.loader_contract import (
    expected_qwen4_ple_tensor_names,
    inspect_qwen4_ple_inventory,
    qwen4_ple_hash_metadata,
)
from vllm_ascend._310p.models.qwen4.ple_mmap import (
    LazyPleEmbedding,
    PleShardUnavailableError,
    qwen4_ngram_row_ids,
    read_safetensors_header,
)

_SHARD_RE = re.compile(r"\.shard_(\d+)\.weight$")
_GIB = 1024**3
_NGRAM_SAMPLES = 1000
_ACCESS_COUNTS = (100_000, 1_000_000)
_SEED = 20261204


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _proc_status() -> dict[str, int]:
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "VmSize:")):
            key, value, _unit = line.split()
            values[key[:-1]] = int(value) * 1024
    return values


def _smaps_for_file(path: Path) -> dict[str, int]:
    target = str(path.resolve())
    fields = {"Size": 0, "Rss": 0, "Shared_Clean": 0, "Private_Clean": 0}
    current = None
    for line in Path("/proc/self/smaps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and "-" in parts[0]:
            current = parts[5] == target
            continue
        if not current:
            continue
        for field in fields:
            if line.startswith(f"{field}:"):
                fields[field] += int(line.split()[1]) * 1024
    return fields


def _system_cached_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("Cached:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cached is unavailable in /proc/meminfo")


def _snapshot(path: Path) -> dict[str, int]:
    return {**_proc_status(), "mapped_file": _smaps_for_file(path), "system_cached": _system_cached_bytes()}


def _sample_rows(
    weights: Path,
    header: dict,
    data_start: int,
    store: LazyPleEmbedding,
    shards: list[int],
    rng: random.Random,
) -> int:
    checked = 0
    with weights.open("rb") as handle:
        for shard in shards:
            name = store.tensor_name.format(shard=shard)
            rows, dim = header[name]["shape"]
            candidates = sorted({0, rows // 2, rows - 1, rng.randrange(rows)})
            payload_start = data_start + header[name]["data_offsets"][0]
            for row in candidates:
                row_id = shard * store.rows_per_shard + row
                direct = os.pread(handle.fileno(), dim * 2, payload_start + row * dim * 2)
                mapped = store.lookup_row(row_id)
                direct_elements = struct.unpack(f"<{dim}H", direct)
                mapped_elements = struct.unpack(f"<{dim}H", mapped)
                if direct_elements != mapped_elements:
                    raise AssertionError(f"mmap row mismatch at shard={shard}, row={row}")
                checked += 1
    return checked


def _audit_random_ngrams(
    config: dict,
    weight_map: dict[str, str],
    weights: Path,
    header: dict,
    data_start: int,
    store: LazyPleEmbedding,
    rng: random.Random,
) -> dict[str, int]:
    text = config["text_config"]
    layer_id = int(text["ple_layer_ids"][0])
    metadata = qwen4_ple_hash_metadata(config, layer_id)
    hits = misses = compared = 0
    with weights.open("rb") as handle:
        for _ in range(_NGRAM_SAMPLES):
            window = tuple(rng.randrange(int(text["vocab_size"])) for _ in range(metadata.ngram_size))
            row_id = rng.choice(qwen4_ngram_row_ids(window, metadata))
            shard_index, local_row = divmod(row_id, store.rows_per_shard)
            name = store.tensor_name.format(shard=shard_index)
            if weight_map.get(name) != weights.name:
                try:
                    store.lookup_row(row_id)
                except PleShardUnavailableError:
                    misses += 1
                    continue
                raise AssertionError(f"unselected shard {shard_index} unexpectedly resolved")

            mapped = store.lookup_row(row_id)
            entry = header.get(name)
            if entry is None:
                raise AssertionError(f"selected shard {shard_index} is absent from sampled header")
            direct_offset = data_start + int(entry["data_offsets"][0]) + local_row * store.embedding_dim * 2
            direct = os.pread(handle.fileno(), store.embedding_dim * 2, direct_offset)
            if struct.unpack(f"<{store.embedding_dim}H", direct) != struct.unpack(
                f"<{store.embedding_dim}H", mapped
            ):
                raise AssertionError(f"hashed row mismatch at global row {row_id}")
            hits += 1
            compared += 1
    return {"samples": _NGRAM_SAMPLES, "hits": hits, "missing_shards": misses, "direct_compared": compared}


def _full_table_vmsize_probe(directory: Path, mapping_bytes: int) -> dict[str, int]:
    with tempfile.NamedTemporaryFile(prefix="qwen4-ple-vm-", dir=directory) as handle:
        handle.truncate(mapping_bytes)
        before = _proc_status()
        mapping = mmap.mmap(handle.fileno(), mapping_bytes, access=mmap.ACCESS_READ)
        try:
            after = _proc_status()
            return {
                "sparse_file_bytes": mapping_bytes,
                "VmSize_before": before["VmSize"],
                "VmSize_after": after["VmSize"],
                "VmSize_delta": after["VmSize"] - before["VmSize"],
                "VmRSS_before": before["VmRSS"],
                "VmRSS_after": after["VmRSS"],
            }
        finally:
            mapping.close()


def _non_ple_category(name: str) -> str:
    if "visual" in name:
        return "vision"
    if ".mtp." in name:
        return "mtp_or_other_auxiliary"
    if ".layers." in name and ".mlp." in name:
        return "language_mlp"
    if ".layers." in name and any(part in name for part in (".linear_attn.", ".self_attn.", ".attn.")):
        return "language_attention"
    if "embed" in name:
        return "embedding"
    if "lm_head" in name:
        return "lm_head"
    if "norm" in name:
        return "norm_or_other"
    return "other"


def run_audit(
    config_path: Path,
    index_path: Path,
    weights: Path,
    expected_sha256: str,
    full_ple_bytes: int | None = None,
) -> dict:
    actual_sha256 = _sha256(weights)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"safetensors SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )

    config = json.loads(config_path.read_text())
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]
    inventory = inspect_qwen4_ple_inventory(weight_map, config)
    if inventory.missing or inventory.unexpected_ple:
        raise ValueError(
            f"PLE inventory mismatch: missing={inventory.missing}, "
            f"unexpected={inventory.unexpected_ple}"
        )

    header, data_start = read_safetensors_header(weights)
    header_names = set(header) - {"__metadata__"}
    indexed_in_file = {name for name, filename in weight_map.items() if filename == weights.name}
    if header_names != indexed_in_file:
        raise ValueError(
            f"index/header disagreement: header-only={sorted(header_names-indexed_in_file)}, "
            f"index-only={sorted(indexed_in_file-header_names)}"
        )
    selected_ple = sorted(name for name in header_names if ".ple." in name)
    non_ple_extras = sorted(name for name in header_names if ".ple." not in name)
    non_ple_checkpoint_names = sorted(set(weight_map) - set(inventory.expected))
    shard_ids = sorted(int(_SHARD_RE.search(name).group(1)) for name in selected_ple if _SHARD_RE.search(name))

    text = config["text_config"]
    config_layer_id = int(text["ple_layer_ids"][0])
    layout = qwen4_ple_hash_metadata(config, config_layer_id)
    rows_per_shard = math.ceil(layout.num_embeddings / int(text["split_ngram_parts"]))
    for shard in shard_ids:
        name = f"model.language_model.layers.{config_layer_id - 1}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        entry = header[name]
        expected_rows = min(rows_per_shard, layout.num_embeddings - shard * rows_per_shard)
        if entry["dtype"] != "BF16" or entry["shape"] != [expected_rows, 128]:
            raise ValueError(f"sampled PLE tensor geometry mismatch for {name}: {entry}")

    rng = random.Random(_SEED)
    rss_samples = {}
    with LazyPleEmbedding(
        checkpoint_dir=weights.parent,
        num_embeddings=layout.num_embeddings,
        embedding_dim=128,
        split_ngram_parts=int(text["split_ngram_parts"]),
        index_filename=index_path.name,
    ) as store:
        before_map = _snapshot(weights)
        rss_samples["before_mmap"] = before_map
        for shard in shard_ids:
            store.lookup_row(shard * rows_per_shard)
        rss_samples["after_mmap"] = _snapshot(weights)

        covered_rows = len(shard_ids) * rows_per_shard
        accesses_done = 0
        for target_count in _ACCESS_COUNTS:
            while accesses_done < target_count:
                row_id = rng.randrange(covered_rows)
                store.lookup_row(row_id)
                accesses_done += 1
            rss_samples[f"after_{target_count}_accesses"] = _snapshot(weights)

        row_checks = _sample_rows(weights, header, data_start, store, shard_ids, rng)
        ngram_checks = _audit_random_ngrams(
            config, weight_map, weights, header, data_start, store, rng
        )
        opened_shards = store.mapped_shards
        opened_bytes = store.mapped_bytes

    table_bytes = layout.num_embeddings * 128 * 2
    full_ple_bytes = table_bytes if full_ple_bytes is None else int(full_ple_bytes)
    if full_ple_bytes < table_bytes:
        raise ValueError("full PLE byte count cannot be smaller than the embedding table")
    vm_probe = _full_table_vmsize_probe(weights.parent, full_ple_bytes)
    if not ngram_checks["hits"] or not ngram_checks["missing_shards"]:
        raise AssertionError(f"random n-gram sample did not exercise both paths: {ngram_checks}")

    return {
        "checkpoint": {
            "config_architecture": config["architectures"],
            "model_type": config["model_type"],
            "configured_ple_layer_ids_one_indexed": text["ple_layer_ids"],
            "revision_file": weights.name,
            "file_bytes": weights.stat().st_size,
            "sha256": actual_sha256,
            "index_ple_required": len(expected_qwen4_ple_tensor_names(config)),
            "index_ple_found": len(inventory.found),
            "index_ple_missing": list(inventory.missing),
            "index_ple_unexpected": list(inventory.unexpected_ple),
            "non_ple_checkpoint_tensor_count": len(non_ple_checkpoint_names),
            "non_ple_checkpoint_tensor_categories": {
                category: sum(_non_ple_category(name) == category for name in non_ple_checkpoint_names)
                for category in sorted({_non_ple_category(name) for name in non_ple_checkpoint_names})
            },
            "sample_header_tensor_count": len(header_names),
            "sample_header_ple_tensor_count": len(selected_ple),
            "sample_header_non_ple_extra_names": non_ple_extras,
            "sampled_shards": shard_ids,
            "uncovered_shard_ids": sorted(set(range(int(text["split_ngram_parts"]))) - set(shard_ids)),
            "uncovered_ple_names": sorted(set(inventory.found) - set(selected_ple)),
        },
        "geometry": {
            "ngram_size": layout.ngram_size,
            "base_vocab_size": int(text["ngram_vocab_size_base"]),
            "heads_per_ngram": layout.heads_per_ngram,
            "num_embeddings_padded": layout.num_embeddings,
            "rows_per_shard": rows_per_shard,
            "table_bytes": table_bytes,
            "table_gib": table_bytes / _GIB,
            "full_ple_bytes": full_ple_bytes,
            "full_ple_gib": full_ple_bytes / _GIB,
        },
        "real_read_validation": {
            "mmap_direct_elementwise_rows_equal": row_checks,
            "random_hashed_ngram_indices": ngram_checks,
            "mapped_shards": list(opened_shards),
            "mapped_virtual_bytes": opened_bytes,
            "rss_curve": rss_samples,
            "full_ple_sparse_vm_probe": vm_probe,
        },
        "limits": [
            "only the single verified weight file was opened",
            "projection, convolution, normalization, and metadata tensor payloads in other files were not read",
            "random n-gram hash metadata was derived from pinned Transformers source/config, not loaded from checkpoint metadata tensors",
            "RSS curve covers real rows only in the selected file's PLE shards",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--full-ple-bytes", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run_audit(args.config, args.index, args.weights, args.expected_sha256, args.full_ple_bytes),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

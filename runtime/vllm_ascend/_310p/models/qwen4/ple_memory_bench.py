# SPDX-License-Identifier: Apache-2.0
"""CPU-only PLE page-cache strategy benchmark for verified safetensors shards."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import mmap
import os
import random
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from vllm_ascend._310p.models.qwen4.loader_contract import qwen4_ple_hash_metadata
from vllm_ascend._310p.models.qwen4.ple_mmap import (
    DEFAULT_TENSOR_NAME,
    qwen4_ngram_row_ids,
    read_safetensors_header,
)

EXPECTED_SHA256 = "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980"
STRATEGIES = ("mmap", "madv_random", "madv_dontneed", "pread_cache")
PAGE_SIZE = mmap.PAGESIZE
SEGMENT_BYTES = 4 * 1024 * 1024


@dataclass
class Shard:
    index: int
    rows: int
    row_bytes: int
    data_offset: int
    file: object
    mapping: mmap.mmap | None = None
    prefix: int = 0

    def open_mapping(self, advice: int | None = None) -> None:
        if self.mapping is not None:
            return
        aligned = self.data_offset - self.data_offset % mmap.ALLOCATIONGRANULARITY
        self.prefix = self.data_offset - aligned
        self.mapping = mmap.mmap(
            self.file.fileno(),
            self.prefix + self.rows * self.row_bytes,
            access=mmap.ACCESS_READ,
            offset=aligned,
        )
        if advice is not None:
            self.mapping.madvise(advice)


class PleRowReader:
    """Four read policies over the same real shard row ranges."""

    def __init__(
        self,
        path: Path,
        header: dict,
        data_start: int,
        shard_ids: list[int],
        rows_per_shard: int,
        budget_bytes: int,
        policy: str,
    ) -> None:
        self.path = path
        self.policy = policy
        self.budget_bytes = budget_bytes
        self.rows_per_shard = rows_per_shard
        self.cache: collections.OrderedDict[int, bytes] = collections.OrderedDict()
        self.cache_rows = max(1, budget_bytes // 256)
        self.segments: dict[int, collections.OrderedDict[int, None]] = {}
        self.segment_limit = max(1, budget_bytes // SEGMENT_BYTES)
        self.segment_lru: collections.OrderedDict[tuple[int, int], None] = collections.OrderedDict()
        self.shards: dict[int, Shard] = {}
        weight_file = path.open("rb", buffering=0)
        for shard_id in shard_ids:
            name = DEFAULT_TENSOR_NAME.format(shard=shard_id)
            entry = header[name]
            rows, columns = map(int, entry["shape"])
            if columns != 128 or entry["dtype"] != "BF16":
                raise ValueError(f"unexpected row geometry for {name}: {entry}")
            start, _end = map(int, entry["data_offsets"])
            self.shards[shard_id] = Shard(
                shard_id, rows, columns * 2, data_start + start, weight_file
            )

    def row(self, row_id: int) -> bytes:
        shard_id, local_row = divmod(row_id, self.rows_per_shard)
        shard = self.shards[shard_id]
        offset = local_row * shard.row_bytes
        if self.policy == "pread_cache":
            cached = self.cache.get(row_id)
            if cached is not None:
                self.cache.move_to_end(row_id)
                return cached
            value = os.pread(
                shard.file.fileno(), shard.row_bytes, shard.data_offset + offset
            )
            if len(value) != shard.row_bytes:
                raise OSError("short pread while reading PLE row")
            self.cache[row_id] = value
            if len(self.cache) > self.cache_rows:
                self.cache.popitem(last=False)
            return value

        advice = mmap.MADV_RANDOM if self.policy == "madv_random" else None
        shard.open_mapping(advice)
        if self.policy == "madv_dontneed":
            segment = offset // SEGMENT_BYTES
            key = (shard_id, segment)
            if key in self.segment_lru:
                self.segment_lru.move_to_end(key)
            else:
                self.segment_lru[key] = None
            while len(self.segment_lru) > self.segment_limit:
                (old_shard_id, old_segment), _ = self.segment_lru.popitem(last=False)
                old = self.shards[old_shard_id]
                segment_start = old.prefix + old_segment * SEGMENT_BYTES
                aligned_start = segment_start - segment_start % PAGE_SIZE
                segment_end = min(
                    len(old.mapping), old.prefix + (old_segment + 1) * SEGMENT_BYTES
                )
                aligned_end = segment_end - segment_end % PAGE_SIZE
                if aligned_end > aligned_start:
                    old.mapping.madvise(
                        mmap.MADV_DONTNEED,
                        aligned_start,
                        aligned_end - aligned_start,
                    )
        assert shard.mapping is not None
        start = shard.prefix + offset
        return shard.mapping[start : start + shard.row_bytes]

    def close(self) -> None:
        for shard in self.shards.values():
            if shard.mapping is not None:
                shard.mapping.close()
        if self.shards:
            next(iter(self.shards.values())).file.close()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _io_bytes() -> int:
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    raise RuntimeError("read_bytes is unavailable")


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS is unavailable")


def _percentile(samples: list[int], percentile: float) -> float:
    ordered = sorted(samples)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * percentile))] / 1000


def _mem_available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is unavailable")


def _process_rss_bytes(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError(f"VmRSS is unavailable for pressure process {pid}")


def _text_queries(
    config: dict,
    text_paths: list[Path],
    shard_ids: list[int],
    rows_per_shard: int,
    limit: int,
) -> tuple[list[int], dict]:
    text = config["text_config"]
    metadata = qwen4_ple_hash_metadata(config, int(text["ple_layer_ids"][0]))
    token_bytes = bytearray()
    for path in text_paths:
        token_bytes.extend(path.read_bytes())
        token_bytes.append(10)
        if len(token_bytes) >= 1_000_000:
            break
    available = set(shard_ids)
    rows: list[int] = []
    hashed = 0
    for index in range(max(0, len(token_bytes) - metadata.ngram_size + 1)):
        window = tuple(token_bytes[index : index + metadata.ngram_size])
        for row_id in qwen4_ngram_row_ids(window, metadata):
            hashed += 1
            if row_id // rows_per_shard in available:
                rows.append(row_id)
                if len(rows) >= limit:
                    return rows, {
                        "source_files": [str(path) for path in text_paths],
                        "source_bytes": len(token_bytes),
                        "tokenizer": "none; raw UTF-8 bytes treated as token IDs",
                        "hashed_rows": hashed,
                "available_shard_unique_rows": len(set(rows)),
                        "selected_coverage": f"shards {min(shard_ids)}..{max(shard_ids)} only",
                    }
    if not rows:
        raise ValueError("no text-derived rows landed in available PLE shards")
    return rows, {
        "source_files": [str(path) for path in text_paths],
        "source_bytes": len(token_bytes),
        "tokenizer": "none; raw UTF-8 bytes treated as token IDs",
        "hashed_rows": hashed,
        "available_shard_unique_rows": len(set(rows)),
        "selected_coverage": f"shards {min(shard_ids)}..{max(shard_ids)} only",
    }


def _drop_file_cache(path: Path) -> str:
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advice is None or not hasattr(os, "posix_fadvise"):
        return "unavailable"
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, advice)
    finally:
        os.close(fd)
    return "best-effort POSIX_FADV_DONTNEED"


def _pressure_worker(size_bytes: int) -> None:
    block = mmap.mmap(-1, size_bytes)
    for offset in range(0, size_bytes, PAGE_SIZE):
        block[offset : offset + 1] = b"\x01"
    print("READY", flush=True)
    try:
        while True:
            time.sleep(60)
    finally:
        block.close()


def _start_pressure(size_bytes: int) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--pressure-worker", str(size_bytes)],
        stdout=subprocess.PIPE,
        text=True,
    )
    if process.stdout is None or process.stdout.readline().strip() != "READY":
        process.kill()
        raise RuntimeError("anonymous pressure worker failed to initialize")
    return process


def _run_policy(
    policy: str,
    path: Path,
    header: dict,
    data_start: int,
    shard_ids: list[int],
    rows_per_shard: int,
    rows: list[int],
    budget_bytes: int,
) -> dict:
    _drop_cache = _drop_file_cache(path)
    faults_before = resource.getrusage(resource.RUSAGE_SELF)
    read_before = _io_bytes()
    rss_peak = _rss_bytes()
    reader = PleRowReader(
        path, header, data_start, shard_ids, rows_per_shard, budget_bytes, policy
    )
    latencies: list[int] = []
    try:
        for query_index, row_id in enumerate(rows):
            start = time.perf_counter_ns()
            reader.row(row_id)
            latencies.append(time.perf_counter_ns() - start)
            if query_index % 256 == 0:
                rss_peak = max(rss_peak, _rss_bytes())
        io_delta = _io_bytes() - read_before
        faults_after = resource.getrusage(resource.RUSAGE_SELF)
        cache_rows = len(reader.cache)
        mapped = sum(len(shard.mapping) for shard in reader.shards.values() if shard.mapping)
    finally:
        reader.close()
    return {
        "strategy": policy,
        "queries": len(latencies),
        "minor_faults": faults_after.ru_minflt - faults_before.ru_minflt,
        "major_faults": faults_after.ru_majflt - faults_before.ru_majflt,
        "read_bytes": io_delta,
        "read_bytes_note": "Linux /proc/self/io read_bytes: storage-layer bytes charged to process",
        "latency_us": {
            "p50": round(_percentile(latencies, 0.50), 3),
            "p95": round(_percentile(latencies, 0.95), 3),
            "p99": round(_percentile(latencies, 0.99), 3),
            "max": round(max(latencies) / 1000, 3),
        },
        "rss_peak_bytes": rss_peak,
        "mmap_virtual_bytes": mapped,
        "pread_cache_rows_peak": cache_rows,
        "cache_drop_request": _drop_cache,
    }


def run_benchmark(args: argparse.Namespace) -> dict:
    path = args.weights.resolve()
    actual_hash = _sha256(path)
    if actual_hash != args.expected_sha256:
        raise ValueError(f"weights SHA-256 mismatch: {actual_hash}")
    header, data_start = read_safetensors_header(path)
    config = json.loads(args.config.read_text())
    text = config["text_config"]
    metadata = qwen4_ple_hash_metadata(config, int(text["ple_layer_ids"][0]))
    rows_per_shard = (metadata.num_embeddings + int(text["split_ngram_parts"]) - 1) // int(
        text["split_ngram_parts"]
    )
    shard_ids = sorted(
        int(name.rsplit("shard_", 1)[1].split(".", 1)[0])
        for name in header
        if ".ple_embedding.ngram_embedding.shard_" in name
    )
    text_rows, text_info = _text_queries(
        config, args.text, shard_ids, rows_per_shard, args.queries
    )
    if len(text_rows) < args.queries:
        text_rows *= (args.queries + len(text_rows) - 1) // len(text_rows)
    text_rows = text_rows[: args.queries]
    uniform_rng = random.Random(args.seed)
    uniform_rows = [
        uniform_rng.randrange(shard_ids[0] * rows_per_shard, (shard_ids[-1] + 1) * rows_per_shard)
        for _ in range(args.queries)
    ]

    available_before_pressure = _mem_available_bytes()
    pressure = _start_pressure(args.pressure_bytes) if args.pressure_bytes else None
    pressure_info = {
        "mem_available_before_bytes": available_before_pressure,
        "mem_available_after_touch_bytes": _mem_available_bytes(),
        "process_rss_after_touch_bytes": _process_rss_bytes(pressure.pid)
        if pressure is not None
        else 0,
    }
    outputs = {}
    try:
        for distribution, rows in (("text_byte_hash", text_rows), ("uniform", uniform_rows)):
            outputs[distribution] = [
                _run_policy(
                    policy,
                    path,
                    header,
                    data_start,
                    shard_ids,
                    rows_per_shard,
                    rows,
                    args.budget_bytes,
                )
                for policy in STRATEGIES
            ]
    finally:
        if pressure is not None:
            pressure.terminate()
            pressure.wait(timeout=30)

    return {
        "checkpoint": {
            "path": str(path),
            "sha256": actual_hash,
            "file_bytes": path.stat().st_size,
            "shards": shard_ids,
            "shard_count": len(shard_ids),
        },
        "settings": {
            "budget_bytes": args.budget_bytes,
            "pressure_bytes": args.pressure_bytes,
            "pressure_method": "separate child process, anonymous mmap, one write per 4KiB page",
            "pressure_observation": pressure_info,
            "queries_per_case": args.queries,
            "segment_bytes": SEGMENT_BYTES,
            "seed": args.seed,
        },
        "text_distribution": text_info,
        "results": outputs,
        "limits": [
            "Raw UTF-8 byte stream is not a Qwen4 tokenizer output.",
            "Only physically present PLE shards are benchmarked; this file contains shards 0..11.",
            "POSIX_FADV_DONTNEED is best effort and does not prove the device cache was cold.",
            "Minor/major faults are process-wide deltas; read_bytes is Linux storage I/O accounting.",
        ],
    }


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--pressure-worker":
        _pressure_worker(int(sys.argv[2]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    parser.add_argument("--text", type=Path, action="append", required=True)
    parser.add_argument("--budget-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--pressure-bytes", type=int, default=4 * 1024**3)
    parser.add_argument("--queries", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    print(json.dumps(run_benchmark(args), indent=2))


if __name__ == "__main__":
    main()

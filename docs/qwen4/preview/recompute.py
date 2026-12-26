# SPDX-License-Identifier: Apache-2.0
"""Recompute archived offline rates. This is not a model runner."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean


SHA256 = "60b0473dbbd81026bdd80257ab51f2516916cbbb731f70cba19d9b0da08dbaf2"


def matrix(data):
    for name, record in data.items():
        label = f"{name:14} TP{record['tp']} K{record['k']}"
        if "spans" in record:
            n, out = record["input"], record["output"]
            before, after = [(out - 1) / mean(group) for group in record["spans"]]
            yield f"{label} {n}+{out} decode {before:.4f} -> {after:.4f}"
        elif "samples" in record:
            for batch, span, wall in record["samples"]:
                yield (f"{label} B{batch} x32 decode {batch*31/span:.3f} "
                       f"generate {batch*32/wall:.3f}")
            if record["extra"]:
                yield f"{label} 512+64 decode {63/mean(record['extra']):.3f}"
        else:
            for row in record["windows"]:
                n, out = row["input"], row["output"]
                ttft, span, wall = map(mean, zip(*row["seconds"]))
                yield (f"{label} {n}+{out} {row['mode']} TTFT {ttft:.3f}s "
                       f"input {n/ttft:.2f} decode {(out-1)/span:.2f} "
                       f"generate {out/wall:.2f}")


if __name__ == "__main__":
    raw = Path(__file__).with_name("timings.json").read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise SystemExit("timings.json changed; verify the source before recalculating")
    print("Rates in tokens/s. Batch rates are aggregate. Input = prompt length / TTFT.")
    print(*matrix(json.loads(raw)), sep="\n")

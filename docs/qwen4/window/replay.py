# SPDX-License-Identifier: Apache-2.0
"""Validate a paired short/full TP1 trace, not a model or a serving claim."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path


REFERENCE = Path(__file__).with_name("window-20261229.json")
ORDER = (4096, 81920, 4096, 81920, 4096, 98304, 4096, 98304)
BUDGET = {4096: 260, 81920: 2048, 98304: 512}


def check(rows):
    fingerprints = [[r["prompt"], r["tokens"]] for r in rows]
    payload = json.dumps(fingerprints, separators=(",", ":")).encode()
    if sha256(payload).hexdigest() != "bdf4bbf416b7035196540004b04380fd6967e33d06498496739da25ea35f0f35":
        raise ValueError("prompt/output fingerprint mismatch")
    if [r["n"] for r in rows] != list(ORDER):
        raise ValueError("expected two 4K/80K cycles followed by two 4K/96K cycles")
    for index, row in enumerate(rows):
        n = row["n"]
        count = BUDGET[n]
        step = index % 4 + 1
        if step == 1:
            waves = 0
        waves += count - 1
        if (row["output"] != count or row["reason"] != ("stop" if n == 4096 else "length")
                or not all(row[k] is True for k in ("ok", "answer", "cold"))):
            raise ValueError(f"row {index + 1}: replay mismatch")
        s = row["stats"]
        if (s["graph"] is not True or s["rank"] != 0 or s["prefill"] != step
                or s["waves"] != waves or s["length"] != n + count - 1
                or s["slot"] != n + count - 2):
            raise ValueError(f"row {index + 1}: scheduler mismatch")
        if not all(0 < x < math.inf for x in (s["peak"], row["ttft"], row["span"])):
            raise ValueError(f"row {index + 1}: invalid measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="?", type=Path, default=REFERENCE)
    args = parser.parse_args()
    rows = json.loads(args.trace.read_text())
    check(rows)
    print("input output TTFT(s) decode(tokens/s) peak(bytes)")
    for r in rows:
        print(r["n"], r["output"], round(r["ttft"], 3),
              round((r["output"] - 1) / r["span"], 3), r["stats"]["peak"])


if __name__ == "__main__":
    main()

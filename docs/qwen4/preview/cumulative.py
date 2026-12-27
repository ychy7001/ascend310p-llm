# SPDX-License-Identifier: Apache-2.0
"""Verify fixed-image reduced records or one complete local four-stage replay."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

from compare import PIN, PROMPTS, check, rates, trial
from stages import STEPS

HERE = Path(__file__).resolve().parent


def replay(path, profile, stage, ref, row):
    with path.open() as f:
        data, = [json.loads(line[6:]) for line in f if line.startswith("STEPS ")]
    check(data["profile"] == profile + "-b1" and data["stage"] == stage, "wrong arm")
    check(data["depth"] == ref["mtp"] and data["calls"].keys() == row["calls"].keys(), "bindings")
    check(all(v > 0 for v in data["calls"].values()), "inactive binding")
    samples = data["samples"]
    check(len(samples) == 6, "missing warmup, trial or EOS control")
    for i, s in enumerate(samples):
        check(s["trial"] == i and s["forced"] is (i < 5) and not s["packs"], "order or mode")
        r, = s["rows"]
        check(r["input"] == 512 and r["prompt"] == PROMPTS[0], "prompt")
        if i < 5:
            check(r["reason"] == "length" and [r["result"]] == row["results"], f"output drift: {stage}/{i}")
        else:
            natural, = row["natural"]
            check(all(r[k] == natural[k] for k in ("output", "reason", "result")), "EOS control drift")
    return rates(ref, [trial(s, ref) for s in samples[:5]])


def report(data, packaged, profile, folder=None):
    base = packaged["runs"][profile + "-b1"]
    check(data["image"] == packaged["image"] and set(data[profile]) == set(STEPS), "image or stages")
    print(profile, "replay" if folder else "recorded", "TTFT input/s decode/s generate/s step-D total-D total-G")
    for stage in STEPS:
        row = data[profile][stage]
        ref = dict(base, mtp=base["mtp"] if stage == "mtp" else 0)
        check(row["depth"] == ref["mtp"] and not row["packs"], "depth or packed prefill")
        if stage == "mtp":
            check(row["results"] == base["results"], "image output")
        if stage != "base":
            check((row["results"] == previous) == (row["first_change"] is None), "output change")
        previous = row["results"]
        if folder:
            values = replay(folder / (stage + ".log"), profile, stage, ref, row)
        else:
            values = rates(ref, row["measured"], warmup=False)
            check(all(isclose(values[i], row[k]) for i, k in
                      [(0, "ttft_s"), (2, "decode_tps"), (3, "generate_tps")]), "recorded rate")
        if stage == "base":
            first = last = values
        elif not folder:
            for i, key in [(2, "decode_tps"), (3, "generate_tps")]:
                check(isclose(row[key + "_increment"], values[i]/last[i]-1)
                      and isclose(row[key + "_cumulative"], values[i]/first[i]-1), "gain")
        print(stage, *(f"{v:.4f}" for v in values), f"{values[2]/last[2]-1:+.2%}",
              f"{values[2]/first[2]-1:+.2%}", f"{values[3]/first[3]-1:+.2%}")
        last = values


if __name__ == "__main__":
    raw = (HERE / "packaged.json").read_bytes()
    check(sha256(raw).hexdigest() == PIN, "changed packaged baseline")
    packaged = json.loads(raw)
    data = json.loads((HERE / "cumulative.json").read_text())
    for name in ("w4", "w8"):
        report(data, packaged, name)
    if len(sys.argv) != 1:
        if len(sys.argv) != 3 or sys.argv[1] not in ("w4", "w8"):
            sys.exit("usage: cumulative.py [w4|w8 LOG_DIRECTORY]")
        report(data, packaged, sys.argv[1], Path(sys.argv[2]))

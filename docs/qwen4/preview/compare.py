# SPDX-License-Identifier: Apache-2.0
"""Recalculate image baselines or compare one matching PREVIEW log at a time."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean
import sys


PIN = "ed61d459f5a58e85e90fd2429996d53d2c413417cad1a0430d48d59bddd04aaf"
PROMPTS = [
    "4499609378ae58c363ea1ed321bc56ebe66150ff45b1bae33946f2462a588fba",
    "31ddffe27a6857987f680c6c299fbd4612ff763f78f565d3bd286ac5c7359e2b",
    "847bfcd1ab193b464c19f1e5d9e857aab09a35e8b27ec6b23cf62a498e958c13",
    "af2ecf00f4717d15c3054869758358b3c1b2818dd4869a4522e68da3635bf965",
    "6c21deefcc285dd52735093b1674efe0161433655162e80524998973cfbca36e",
    "543d0529bcf700acc1d91cebc062c60a68be63bfbbab772bf1d80b2ac8cfd732",
    "948b8056122dede422efc84107e479534e90986b656b98c94d9846436bb67a18",
    "52b367d20f2dc06804836fd0f7a550fd72c62ec87ddebaf693ef0010906ed220",
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def trial(sample, reference):
    rows = sample["rows"]
    check(len(rows) == sample["prefill"] == reference["batch"], "batch")
    check(len({r["first"] for r in rows}) == 1, "staggered first token")
    for i, row in enumerate(rows):
        check(row["prompt"] == PROMPTS[i] and row["input"] == 512-48*i, "input drift")
        check(row["output"] == reference["output"], "output length")
        check(0 < row["first"] < row["last"] and isfinite(row["last"]), "timestamps")
    first = rows[0]["first"]
    return dict(trial=sample["trial"], wall_s=sample["wall"], ttft_s=[r["ttft"] for r in rows],
                span_s=max(r["last"] for r in rows)-first, waves=sample["waves"],
                proposed=sample["proposed"], accepted=sample["accepted"])


def rates(ref, trials, *, warmup=True):
    batch, output = ref["batch"], ref["output"]
    start = 0 if warmup else 1
    check([r["trial"] for r in trials] == list(range(start, 5)), "trial order or count")
    for r in trials:
        check(0 < r["span_s"] < r["wall_s"] and isfinite(r["wall_s"]), "time")
        check(len(r["ttft_s"]) == batch and all(0 < t <= r["wall_s"] for t in r["ttft_s"]), "TTFT")
        check(all(k in {"1", "2", "4", "8"} and int(k) <= batch and type(v) is int and v >= 0
                  for k, v in r["waves"].items()), "decode waves")
        anchors = sum(int(k)*v for k, v in r["waves"].items())
        check(0 <= r["accepted"] <= r["proposed"] <= ref["mtp"]*anchors
              and anchors+r["accepted"] == (output-1)*batch, "token accounting")
    measured = trials[1:] if warmup else trials
    ttft = mean(t for r in measured for t in r["ttft_s"])
    return (ttft, sum(512-48*i for i in range(batch))/ttft,
            batch*(output-1)/mean(r["span_s"] for r in measured),
            batch*output/mean(r["wall_s"] for r in measured))


def main(paths):
    data = Path(__file__).with_name("packaged.json").read_bytes()
    check(sha256(data).hexdigest() == PIN, "changed reference")
    refs = json.loads(data)["runs"]
    print("profile TTFT(s) input/TTFT decode generate (tokens/s)")
    for name, ref in refs.items():
        values = rates(ref, [ref["warmup"], *ref["measured"]])
        check(values == tuple(ref[k] for k in ("ttft_s", "input_per_ttft", "decode_tps", "generate_tps")),
              "reference mismatch")
        print(name, *(round(v, 4) for v in values))
    for path in paths:
        with Path(path).open() as f:
            record, = [json.loads(line[8:]) for line in f if line.startswith("PREVIEW ")]
        name = record["profile"]
        ref = refs[name]
        trials = [trial(s, ref) for s in record["samples"]]
        drift = [(s["trial"], i) for s in record["samples"] for i, r in enumerate(s["rows"])
                 if r["result"] != ref["results"][i]]
        check(not drift, f"{name}: output fingerprint mismatch at (trial, slot): {drift}")
        print("replay", name, *(round(v, 4) for v in rates(ref, trials)))


if __name__ == "__main__":
    main(sys.argv[1:])

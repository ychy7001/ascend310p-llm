# 310P3 replay / 交付复测 2026-12-29

复测不改变正式默认版本。TP1 在同一进程交替运行 4K 和满窗，两轮后正常关闭，
两档分属不同进程。强制越过停止符仅测调度容量，答案只比较首次自然停止前的内容。
96K 保持显式实验档；不能把单芯长窗、双芯短窗速度与并发拼成在线规格。

## TP1: Preview 2, Eco W4, K0

Atlas 300I DUO, driver 26.1.1, CANN 9.3.0.P036, OPP 9.3, vLLM 0.35.0,
imported image ID `f73776a29c2c6bd1cc6702e21ad53893f7db69bae7dc1357745cd5356ea1bbd5`.
One chip, one slot. The fixed boundary harness checks both one-token overflow
guards, runs 4096/full/4096/full and closes the engine. Eight of eight rows
matched the pinned input, full token output and natural answer prefix. Full
rows force length beyond EOS for *capacity only*. These are repeated inputs,
not eight independent quality cases or a soak test.

| Input + output | TTFT (s), both runs | Decode (tokens/s) | Peak allocated (bytes) | Minimum sampled free (MB) |
|---|---|---|---:|---:|
| 81920 + 2048 | 89.739 / 89.746 | 15.617 / 15.684 | 38174560256 | 4937 |
| 98304 + 512 | 111.394 / 111.264 | 14.996 / 14.992 | 40795342848 | 2149 |

Run `python3 docs/qwen4/window/replay.py` to recalculate the [compact trace](window-20261229.json).
An optional JSON array with the same fields checks another run against these fingerprints,
row order and scheduler counters, without assuming identical timings. The script
does not re-run inference or verify hardware, free-memory samples or input provenance.
Sampled free is 44277 minus the largest device memory use observed across the run.

## TP2: first preview, W8A8

Separate [pinned image and model](../preview/RUN.md), CANN 9.2.1, same card,
both chips. Verified 61 files against the manifest. K0 digit smoke returned 5.
[compare.py](../preview/compare.py) accepted all five trials per packaged profile,
including the output fingerprints. Rates use the published synthetic workloads.

| Profile | TTFT (s) | Input/TTFT | Decode | Generate |
|---|---:|---:|---:|---:|
| W8 B1 K3 | 0.6141 | 833.7909 | 36.4646 | 27.5696 |
| W8 B8 K1 | 2.9029 | 948.0054 | 140.6360 | 55.3702 |

No change to the production default. These are **short offline** TP2 results.
Require a separately validated long-context TP2 engine, resident HTTP, streaming,
tool and image capability checks as applicable, matched quality and sustained
load on the target driver before any online replacement. Do not extrapolate
TP1 window sizes to TP2 or use batch throughput as single-request speed.

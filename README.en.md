# Ascend 310P LLM

[中文](README.md) · English | [Weights, versions & results](docs/MATRIX.md) | [Kernels](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels) | [Sources](docs/provenance.md) · [NOTICE](NOTICE)

Text inference, quantization tools and reproducible experiments on Atlas 300I DUO. TP1 and TP2 count 310P3 chips, not boards. Community work, not an official Huawei, Qwen or vLLM release.

## Choose a model and runtime

| Model | Status | Profile and limits | Start here |
|---|---|---|---|
| Qwen3.6-35B-A3B | **Default for two chips** | W8A8 TP2 · native WY · MTP2 · Decode Graph · eager mask reuse · 262144 | [Image & rollback](docs/qwen36/w8a8-wy-delivery.md) · [Deploy](docs/qwen36/w8a8-262k.md) |
| Qwen3.6-35B-A3B | Single-chip weights published | W4A8 SSZ TP1 · BF16 MTP · start with 4K C16; C8 is experimental | [ModelScope](https://www.modelscope.cn/models/ychy7001/Qwen3.6-35B-A3B-W4A8-SSZ-MTP-310P) · [Validation](docs/qwen36/README.md) |
| Qwen3.8-Flash-Next | Two-chip experiment | TP2/EP2 · G128 · C16 · MTP0 · Graph · 16K tested; 32K not scheduled | [Weights & patches](docs/qwen38/README.md) · [Bring-up](docs/qwen38/bring-up.md) |
| Qwen4-35B-A3B | Preview 1 · pinned image | W4A8 TP1 / W8A8 TP2 · offline, K0 for normal prompts | [Run](docs/qwen4/preview/RUN.md) · [Results](docs/qwen4/preview/README.md) |
| Qwen4-35B-A3B | Experimental Research Preview 2 — Source Release | W4A8 TP1 · **80K+2048** · 96K+512 opt-in only | [Deploy](docs/qwen4/window/README.en.md) · [Build](runtime/qwen4_window/README.md) |

Qwen4 long context ships as source only. Use Eco W4, the specified BF16 inputs and a local INT4 OPP 9.3 build. One FP16 KV slot, MTP and APC off. No HTTP or multi-turn service. The standalone W8 checkpoint is not interchangeable.

Qwen4 weights · [W8A8 TP2 (ModelScope)](https://www.modelscope.cn/models/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P) · [Eco-Tech W4A8 TP1](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8)

## Qwen4 measurements

| Profile | Input + output | TTFT (s) | Decode (tok/s) | Generate (tok/s) | Retrieval |
|---|---:|---:|---:|---:|---:|
| P1 W4 TP1 B1 K1 | 512+64 | 1.234 | 29.53 | 19.08 | n/a |
| P1 W8 TP2 B1 K3 | 512+64 | 0.615 | 36.54 | 27.59 | n/a |
| P1 W4 TP1 B8 K1 | 2752+256 | 7.069 | 96.68 | 26.70 | n/a |
| P1 W8 TP2 B8 K1 | 2752+256 | 2.909 | 139.50 | 55.12 | n/a |
| P2 W4 TP1 B1 K0 · 80K | 81920+1120 | 91.24 | 15.60 | n/a | 60/60 |
| P2 W4 TP1 B1 K0 · 96K | 98304+260 | 112.95 / 111.49 | 14.97 | n/a | 36/36 twice |

[Preview 1](docs/qwen4/preview/README.md) uses fixed-length synthetic requests. B1 is a single stream; B8 reports offline batch totals. K is speculative depth. Decode excludes the first token; Generate includes prefill.
[Preview 2](docs/qwen4/window/README.en.md) uses natural stops on synthetic retrieval tasks, with two distinct 96K prompts. The 2048 / 512 output limits are not actual lengths. These are not paired speed comparisons.

## Find the evidence

- [Qwen3.6](docs/qwen36/release-validation.md) · Release checks and sampled quality. The default W8 and ModelScope W4 are different artifacts.
- [Qwen3.8](docs/qwen38/gdn-causal-mask-bug.md) · GDN causal mask fix. See the model guide for checkpoint, patches and scheduling limits.
- [Qwen4](docs/qwen4/preview/README.md) · TTFT, decode, generation and GSM subsets are separate. Long-context quality and forced capacity use different runs.

## Code and maintenance

[Runtime](runtime/) and [deployment](deploy/) are separate. [Tools](tools/) convert and check artifacts; [experiments](experimental/) are not defaults. See the [docs](docs/README.md), [archives](results/README.md) and [upstream record](docs/MATRIX.md#upstream).

Selected community W4 modules retain their attribution and local changes. Model integrations, operators, weights and dependencies have separate origins. [Apache-2.0](LICENSE) · [Qwen4 sources](docs/qwen4/preview/SOURCES.md) · [Technical notes (Chinese)](https://www.zhihu.com/column/c_2097812513450734740)

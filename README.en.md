# Ascend 310P LLM Inference Adaptation

English | [中文](README.md)

**[Qwen4-35B-A3B on 310P3: research preview](docs/qwen4/preview/)**:
offline W4A8 TP1 / W8A8 TP2, weights, pinned image, benchmark and contribution plan.
Experimental only. Qwen3.6 remains the default delivery.

**[Experimental Research Preview 2 — Source Release](docs/qwen4/window/README.en.md)**

W4A8 TP1: 80K+2048 primary, 96K+512 opt-in. [Seven prefill library pairs](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md), CANN 9.3 and locally built INT4 OPP 9.3. Source only, no new image.

[Preview 1 weights and image](docs/qwen4/preview/RUN.md) | [Performance, quality and replay](docs/qwen4/preview/README.md) | [Ascend C kernels](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/475fa9e6f0ccbca1fb445941b955425108da8d99/QWEN4.md)

This repository maintains internal inference engine releases, source and qualification records for Atlas 300I DUO (Ascend 310P3): low-bit MoE operators, speculative decoding (MTP), INT8 KV cache (C8), decode graphs, and long-context validation. Every claim links to raw data, and verified results are kept separate from experimental ones.

> Not an official Huawei, Qwen or vLLM release. The code builds on the community [opensensor/vllm-ascend](https://github.com/opensensor/vllm-ascend) 310P W4 work; see [provenance](docs/provenance.md) and [NOTICE](NOTICE). Detailed docs are currently written in Chinese.

A narrative walkthrough of the adaptation work is published on Zhihu (in Chinese): [昇腾 310P 推理适配笔记](https://www.zhihu.com/column/c_2097812513450734740), covering capacity planning, bring-up troubleshooting and operator bug hunts. This repository holds the raw data and reproduction entry points.

## Status

**Default delivery for dual 310P: Qwen3.6-35B-A3B-W8A8 with native WY, MTP2 and eager mask reuse.** See [image, checkpoint, qualification and rollback](docs/qwen36/w8a8-wy-delivery.md). Use W4A8 TP1 for single-card deployments.

| Model | Configuration | Scenario | Status | Entry |
| --- | --- | --- | --- | --- |
| Qwen4-35B-A3B | W4A8 TP1 / W8A8 TP2 | Offline research preview | Preview 1 image; Preview 2 W4 source | [Qwen4](docs/qwen4/preview/) |
| Qwen3.6-35B-A3B | W8A8 + native WY + MTP2 + main-model graph + eager mask reuse, TP2, 262144 context, scheduler concurrency cap 4 | Default dual-card release | Published and verified; 32K cold prefill throughput +7.55%, 540 bitwise-identical FP16 operator comparisons | [W8A8 262K reproduction](docs/qwen36/w8a8-262k.md) |
| Qwen3.6-35B-A3B | W4A8 + BF16 MTP, TP1, decode graph, 112K | Single-card profile; fallback when two devices are unavailable | Passed startup, generation and long-context retrieval on real 310P3 | [qwen36](docs/qwen36/README.md) |
| Qwen3.6-35B-A3B | C8 (INT8 KV) | Experimental backend | Relies on an updatable-graph workaround | [C8](docs/qwen36/c8.md) |
| Qwen3.6-35B-A3B | TP2 C8, batched concurrency, multimodal, formal P95 | — | **Not validated** | — |
| Qwen3.8-Flash-Next | W4A8 + C16, TP2/EP2 (two 310P), MTP0, decode graph | — | Validated up to 16K; a 32K request could not be scheduled | [qwen38](docs/qwen38/README.md) |
| Qwen3.8-Flash-Next | MTP, C8, concurrency, full quality eval | — | **Not validated** | — |

## Weights

| Artifact | Location | Status |
| --- | --- | --- |
| Qwen3.6-35B-A3B-W4A8-SSZ-MTP-310P | [ModelScope](https://www.modelscope.cn/models/ychy7001/Qwen3.6-35B-A3B-W4A8-SSZ-MTP-310P) | Published; all 64 files checked by SHA256 ([record](docs/qwen36/release-validation.md)) |
| Qwen3.8 | Uses community [matteiuspi/Qwen3.8-Flash-Next-W4A16-G128-300i](https://huggingface.co/matteiuspi/Qwen3.8-Flash-Next-W4A16-G128-300i) (Qwen Community License 1.0); weights are not republished, see [qwen38](docs/qwen38/README.md) for download and license notes | — |

## Representative results (single stream, fixed protocol, not P95)

- Qwen3.6 MTP2 vs MTP1 (112K graph, 32K in / 256 out): decode 23.20 → 28.94 tok/s (~+24.8%), prefill ~−0.8%.
- Qwen3.6 MindIEQ long-prefill routing vs stock W4 (median of five alternating runs): 8K +23.29%, 32K +20.69%, decode change < 0.5%.
- Qwen3.8 TP2 decode graph (512/128, median of three): 13.87 → 16.67 tok/s (~+20%).
- Qwen3.8 TP2: fixed a causal-mask bug in the community GDN prefill kernel (wrong output at token 56 for T≥64): [write-up](docs/qwen38/gdn-causal-mask-bug.md), [patch](patches/qwen38/gdn-causal-mask-vector.patch), [raw record](results/qwen38/tp2-serving-20261018/README.md).

## Who did what

| Part | Origin |
| --- | --- |
| 310P W4 base operators, qwen4_exp model code | Community (matteius / opensensor), original copyright retained |
| Qwen3.6 adaptation, ModelSlim conversion, BF16 MTP, weight release | This project |
| C8 paged-KV operators and vLLM integration | This project (experimental) |
| MindIEQ prefill routing, A8 quantization | This project; external matrix classes stay under the CANN license and are not vendored |
| GDN state-row bug diagnosis and fix | This project; upstream [vllm-ascend#18730](https://github.com/vllm-project/vllm-ascend/pull/18730) (under review), issue #17856 |
| GDN WY/FwdH/FwdO rewrite | Upstream PR #17640 (others) |
| Qwen3.8 TP2 capacity audit, GDN mask fix, budget patch, graph validation | This project, on pinned community forks |

## Layout

`docs/qwen36`, `docs/qwen38`, `results/qwen36`, `results/qwen38` hold per-model docs and raw data. `deploy/` holds the three deployment profiles (see [deploy/README.md](deploy/README.md)). Results directories are indexed in [results/README.md](results/README.md). Shared code lives in `tools/`, `scripts/`, `experimental/`, `native-overlay/`, `runtime/`, `bootstrap/`, `benchmarks/`, `deploy/`, `patches/`. Earlier paths remain reachable through Git history.

## Known limitations

- The default WY/MTP2 main graph uses the qualified 310P compatibility layer. C8 and other experimental profiles are separate from the default release.
- The public `build-native.sh` has not been run verbatim end to end in a fresh environment.
- Performance follows each recorded protocol. The mask increment uses real-operator output parity gates, with scope and results preserved in the release record.
- This repository maintains the internal engine release source, image references and qualification records. Site configuration and credentials are managed by each deployment environment.

License: Apache-2.0. Third-party licenses: see NOTICE.

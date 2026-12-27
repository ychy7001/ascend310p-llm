# 310P3 · 模型、权重与验证 / Models, weights and validation

[中文](../README.md) · [English](../README.en.md) · 2026-12-27

## 选型与兼容 / Compatibility

| Model | Checkpoint → runtime | Verified stack / 入口 | Boundary / 边界 |
|---|---|---|---|
| Qwen3.6-35B-A3B | W8A8 TP2 · native WY · MTP2 | [20261114](qwen36/w8a8-wy-delivery.md) · CANN 9.1.0-beta.1 · [262144](qwen36/w8a8-262k.md) | 双芯默认 / default; supply the matching ModelSlim W8 separately; no public W8 download specified |
| Qwen3.6-35B-A3B | [SSZ](https://www.modelscope.cn/models/ychy7001/Qwen3.6-35B-A3B-W4A8-SSZ-MTP-310P) signed INT4 routed experts, A8 dynamic, BF16 MTP | CANN 9.1 · v0.23.0.post1-310p + [custom OPP & extension](qwen36/README.md) | TP1 C16 first; [C8](qwen36/c8.md) 独立实验 / experimental |
| Qwen3.8-Flash-Next | [matteiuspi W4A16 G128](https://huggingface.co/matteiuspi/Qwen3.8-Flash-Next-W4A16-G128-300i/tree/d32978ccdde1729caec0034571b03a14779698e9) → W4A8 runtime | CANN 9.1.0 · [paired forks](qwen38/bring-up.md) ffa980c1 + 3ab5dda29 | TP2/EP2, 16K, C16, MTP0; Qwen Community License 1.0; 不转载 / external only |
| Qwen4-35B-A3B Preview 1 | [Eco W4](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) + BF16 → TP1, INT8 PLE; [W8](https://www.modelscope.cn/models/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P) → TP2, BF16 PLE | [Pinned image](qwen4/preview/RUN.md) · CANN 9.2.1 · vLLM 0.32.0 | 两档 BF16 MTP / both retain BF16 MTP; K0 default; short profile 1024 total |
| Qwen4 Preview 2 | Eco W4 + BF16 → 40 N16/G128 banks | [Source](qwen4/window/README.md) · [English](qwen4/window/README.en.md) · CANN 9.3.0.P036 · vLLM 0.35.0 · [7 pairs](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md) | TP1, K0, FP16 KV, APC off; [local OPP 9.3](../runtime/qwen4_window/BUILD.md); legacy 9.1 is not automatic fallback |

## 性能与精度 / Measurements

解码速率仅计算解码阶段，非端到端吞吐或 P95。不同配置、输入和评测批次不可拼接。
Decode rates exclude prefill. Do not combine profiles or evaluation runs. K denotes speculative depth.

| Protocol | Speed or capacity / 性能或容量 | Quality or scope / 证据 |
|---|---|---|
| [3.6 W8](qwen36/w8a8-wy-delivery.md) · eager mask | 32K cold prefill +7.55% | 540 FP16 same-call checks, bitwise; 不是模型精度 / not model accuracy |
| [3.6 W4](qwen36/quality.md) | TP1 4K eager · MTP1 · C8 | GSM8K subset 32/32 vs FP16 KV 31/32, one truncation; no superiority claim |
| [3.8](qwen38/README.md) · 512+128 | Graph 13.87 → 16.67 tok/s | 16K tested; 32K unscheduled; 无完整质量评测 / no full evaluation |
| [4 Preview 1](qwen4/preview/README.md) · B1 512+64 | W4 K1 29.53, W8 K3 36.54 tok/s | Separate GSM64: W4 K0/K1 61/59, W8 K0/K3 60/61 out of 64. Do not substitute the other K0 series (63/58). |
| [4 Preview 2](qwen4/window/README.md) · natural stop | 81920→1120: 91.24 s TTFT, 15.60 tok/s; 98304→260: 112.95 / 111.49 s, 14.97 tok/s | Synthetic retrieval 60/60, 36/36 twice. 强制定长另测 / forced capacity separately: 81920+2048 and 98304+512, no quality score. |

## Upstream

- [#18730](https://github.com/vllm-project/vllm-ascend/pull/18730) · ychy7001 · GDN ragged MTP state rows · 已关闭未合并 / closed without merge. 同一 HEAD `50fbb5a9` 重提 / resubmitted as [#21864](https://github.com/vllm-project/vllm-ascend/pull/21864) (open).
- [#17640](https://github.com/vllm-project/vllm-ascend/pull/17640) · GruntovDima · GDN prefill · 他人贡献，已合并 / external, merged. Local WY tests and historical patches are separate.
- [#28798](https://github.com/vllm-project/vllm-ascend/pull/28798) · ychy7001 · 310P softmax identity scaling · 审阅中 / open. Eager routing microbenchmark only.
- [Legacy SplitFuse](upstream/README.md) · 归档 / archived; not a merged feature.

## 来源 / Attribution

[provenance](provenance.md) · [NOTICE](../NOTICE) · [Qwen4 method references](qwen4/preview/SOURCES.md) · [build dependencies](../runtime/qwen4_window/DEPENDENCIES.md)

| Scope | Source and change / 来源与改动 |
|---|---|
| [qwen4_exp](../runtime/vllm_ascend/models/qwen4_exp/) · [native-overlay](../native-overlay/) | [opensensor](https://github.com/opensensor/vllm-ascend/tree/0637d3baa6bc2000ba6433b301f233c6516847b4), matteius & vLLM contributors. 社区 W4 子集加本地修改 / selected code plus local ModelSlim, activation/SwiGLU packing and accumulation changes. |
| [Qwen3.6 adapter](../runtime/vllm_ascend/models/qwen36_w4_patch.py) · [tools](../tools/) | 本项目 / local checkpoint adaptation, expert ownership, conversion, BF16 MTP. MindIEQ experiments use external CANN-licensed matrix code; see NOTICE. |
| [WY compatibility](../runtime/wy_compat/) | 本地 Graph 兼容与 eager mask 复用 / local Graph compatibility and mask reuse; not authorship of upstream WY. |
| [Qwen3.8](qwen38/README.md) | 社区模型与双 fork / community checkpoint and forks; local capacity work, causal mask fix, budget and optional HCCL patch. |
| [Qwen4](../runtime/vllm_ascend/_310p/models/qwen4/) · [long windows](../runtime/qwen4_window/) | 本项目离线集成与验收 / local offline integration and tests; Qwen models, Eco weights, WY and vendor software are separate inputs, not covered by the repository license. |

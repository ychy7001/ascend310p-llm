# Ascend 310P LLM

中文 · [English](README.en.md) | [权重、版本与实测](docs/MATRIX.md) | [算子](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels) | [来源](docs/provenance.md) · [NOTICE](NOTICE)

Atlas 300I DUO 上的文本推理适配、量化工具和复现实验。TP1 用一颗 310P3，TP2 用两颗，不按板卡张数计。社区项目，非华为、Qwen 或 vLLM 官方发行。

## 先选模型和运行方式

| 模型 | 交付状态 | 配置与边界 | 从这里开始 |
|---|---|---|---|
| Qwen3.6-35B-A3B | **双芯默认交付** | W8A8 TP2 · native WY · MTP2 · Decode Graph · eager mask 复用 · 262144 | [固定镜像与回滚](docs/qwen36/w8a8-wy-delivery.md) · [部署](docs/qwen36/w8a8-262k.md) |
| Qwen3.6-35B-A3B | 单芯权重已发布 | W4A8 SSZ TP1 · BF16 MTP · 先跑 4K C16，C8 为独立实验 | [ModelScope](https://www.modelscope.cn/models/ychy7001/Qwen3.6-35B-A3B-W4A8-SSZ-MTP-310P) · [验证](docs/qwen36/README.md) |
| Qwen3.8-Flash-Next | 双芯实验 | TP2/EP2 · G128 · C16 · MTP0 · Graph · 16K 验证，32K 不调度 | [权重与补丁](docs/qwen38/README.md) · [排障](docs/qwen38/bring-up.md) |
| Qwen4-35B-A3B | Preview 1 · 固定镜像 | W4A8 TP1 / W8A8 TP2 · 离线，普通请求默认 K0 | [运行](docs/qwen4/preview/RUN.md) · [实测](docs/qwen4/preview/README.md) |
| Qwen4-35B-A3B | Experimental Research Preview 2 — Source Release | W4A8 TP1 · **80K+2048** · 96K+512 显式实验 | [部署](docs/qwen4/window/README.md) · [构建](runtime/qwen4_window/README.md) |

Qwen4 长窗只发布源码，不提供新镜像。需要 Eco W4、指定 BF16 文件和本地构建的 INT4 OPP 9.3。单槽 FP16 KV，关闭 MTP、APC；不提供 HTTP 或多轮服务。W8 独立权重不能替代这套输入。

Qwen4 权重 · [W8A8 TP2 (ModelScope)](https://www.modelscope.cn/models/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P) · [Eco-Tech W4A8 TP1](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8)

## Qwen4 代表性实测

| 版本与配置 | 输入 + 实际输出 | TTFT (s) | Decode (tok/s) | Generate (tok/s) | 检索 |
|---|---:|---:|---:|---:|---:|
| P1 W4 TP1 B1 K1 | 512+64 | 1.234 | 29.53 | 19.08 | 未测 |
| P1 W8 TP2 B1 K3 | 512+64 | 0.615 | 36.54 | 27.59 | 未测 |
| P1 W4 TP1 B8 K1 | 2752+256 | 7.069 | 96.68 | 26.70 | 未测 |
| P1 W8 TP2 B8 K1 | 2752+256 | 2.909 | 139.50 | 55.12 | 未测 |
| P2 W4 TP1 B1 K0 · 80K | 81920+1120 | 91.24 | 15.60 | 未报告 | 60/60 |
| P2 W4 TP1 B1 K0 · 96K | 98304+260 | 112.95 / 111.49 | 14.97 | 未报告 | 两次均 36/36 |

[Preview 1](docs/qwen4/preview/README.md) 是定长合成测试，B1 为单流，B8 为离线批次合计，K 为推测深度。Decode 不计首 token，Generate 含预填充。
[Preview 2](docs/qwen4/window/README.md) 是自然停止的合成检索，96K 为两道不同题。2048 / 512 是输出上限，不是实际生成量。两版不作加速对照。

## 按问题查证据

- [Qwen3.6](docs/qwen36/release-validation.md) · 发布校验与抽样质量；默认 W8 和 ModelScope W4 是不同制品。
- [Qwen3.8](docs/qwen38/gdn-causal-mask-bug.md) · GDN 因果掩码修复；社区权重、补丁和调度边界见模型页。
- [Qwen4](docs/qwen4/preview/README.md) · 分开报告 TTFT、解码、端到端速率与 GSM 子集；长窗另看自然停止和强制定长。

## 代码与维护

[运行时](runtime/) 与 [部署](deploy/) 分开管理；[工具](tools/) 用于转换和校验，[实验](experimental/) 不代表默认启用。查阅 [文档索引](docs/README.md)、[历史数据](results/README.md) 及 [上游记录](docs/MATRIX.md#upstream)。

保留了社区 W4 模块及其本地修改；模型适配、算子、权重和外部依赖分别署名。 [Apache-2.0](LICENSE) · [Qwen4 sources](docs/qwen4/preview/SOURCES.md) · [知乎专栏](https://www.zhihu.com/column/c_2097812513450734740)

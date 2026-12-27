# Qwen4-35B-A3B on Ascend 310P3 | Experimental Research Preview

2026-12-27。非官方、离线 vLLM V1 实验，不是生产版本或服务 SLA。
W4A8 TP1 用一个芯片，W8A8 TP2 用两个芯片。K0 关闭推测，K1/K3 分别为
MTP 深度 1/3。[镜像与运行命令](RUN.md) · [W8 权重](https://www.modelscope.cn/models/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P) ·
[Eco W4](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) · [来源与许可边界](SOURCES.md)

## Offline preview | current image

Ascend 310P3, x86_64, CANN 9.2.1, vLLM 0.32.0. Use the [pinned image and checkpoint instructions](RUN.md).
This is a custom V1 worker, **not** an upstream model support claim. No HTTP service, prefix
caching or 96K context in this image profile. The image includes additional native dependencies;
the two source repositories alone are not a reproducible image build.

| Profile | Input + output (total) | TTFT s | Input/TTFT | Decode tok/s | Generate tok/s |
|---|---:|---:|---:|---:|---:|
| W4 TP1 B1 K1 | 512+64 | 1.234 | 415.0 | 29.53 | 19.08 |
| W8 TP2 B1 K3 | 512+64 | 0.615 | 832.0 | 36.54 | 27.59 |
| W4 TP1 B8 K1 | 2752+256 | 7.069 | 389.3 | 96.68 | 26.70 |
| W8 TP2 B8 K1 | 2752+256 | 2.909 | 946.1 | 139.50 | 55.12 |

[Synthetic workload](../../../benchmarks/ascend310p/qwen4_preview.py): greedy, ignore EOS,
one warmup then four trials. B8 is one offline batch, inputs 512 down to 176 in steps
of 48, output 32 per request. W8 B8 uses packed prefill. Decode excludes each first
token and uses a shared start to last finish. Generate uses the full generate call.
Input rate uses total prompt tokens divided by mean TTFT. These intervals overlap.
Recompute [these timings](packaged.json) with `python3 docs/qwen4/preview/compare.py`.

K0 is the default for normal prompts. On a separate 64-question GSM8K subset
(512 output cap, normal stop and strict final numeric format), W4 K0/K1 scored
61/59 and W8 K0/K3 scored 60/61 out of 64. MTP can change outputs and truncation.
This is not a full benchmark or evidence of quality parity with BF16.

## Contributor plan

This is our proposed scope, not a vLLM-Ascend roadmap or a request to reserve work.

1. Available here: [model runtime](../../../runtime/vllm_ascend/_310p/models/qwen4/),
   [W8 export](../../../tools/export_qwen4_w8.py), [Eco repacking](../../../tools/cache_qwen4_eco.py),
   [kernel sources and gates](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/b6d5540b2c453f571301b5904c5849128178b902/QWEN4.md).
2. First proposed upstream unit: signed N16 W4 expert expansion for eligible MoE prefill,
   including a caller, metadata checks, fallback and tests. [Standalone device evidence](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/b6d5540b2c453f571301b5904c5849128178b902/gates/w4-expand/310p3-20261227.json)
   uses CANN 9.3.0.P036, **not** this image. No integrated speedup claimed.
3. Coordinate with [#25070](https://github.com/vllm-project/vllm-ascend/issues/25070),
   [#25587](https://github.com/vllm-project/vllm-ascend/pull/25587) and
   [#26606](https://github.com/vllm-project/vllm-ascend/pull/26606) on format and consumer.
   Evaluate W8 TP2 and QSA separately; require quality, memory and scheduler checks
   before widening scope. No replacement scheduler proposed upstream.

## Historical experiments | 以下不是当前镜像成绩

下面的快照使用不同输入、配置或工具链，不能组合成一个产品档位。

### 如何复算历史数据

从仓库根目录运行 `python3 docs/qwen4/preview/recompute.py`。仅依赖 Python 标准库。
[计时数据](timings.json)中每条记录有原件和构建清单 SHA256，时间单位秒。
`runtime.digest` 是运行清单中模型 Python 文件名到 SHA256 的有序 JSON 摘要。
`closest` 是在研究分支历史中逐文件比对后差异最少的提交，可能尚未公开；
`unmatched` 列出不在该提交或字节不同的文件。即使为空也不证明运行环境完全等价。
本快照支持校验计时和复算，**不含**原始留出集、权重、运行镜像、完整框架或已对齐的重跑环境。

计量单位为 tok/s。所有速率基于时长，重复单流取总间隔数除以总秒数。
解码不含首 token。generate 为输出数除以整个 generate 墙钟秒数，包含首 token 和
预填充，不含模型加载、首次建图、分词、网络。输入速率为输入长度 / TTFT，
包含首 token 开销，不是纯算子吞吐。固定长度组采用贪心、忽略 EOS；自然结束另列。

## 短窗与 MTP

2026-12-25，CANN 9.2.1，vLLM-Ascend v0.32.0rc1-310p 环境，镜像 ID 前缀
`d56f7d055c81`，native WY，TASK_QUEUE_ENABLE=0。
W4 为 Eco-Tech W4、INT8 PLE；W8 为逐输出通道量化分片、BF16 PLE。两者使用原始 BF16 MTP 权重。
原始 BF16 快照 `04cbdb17f3178938b2528c7056c7115056fa285c`，
Eco 快照 `2b3c63170839dd188025a5aaf96d73336fde2e49`。这些标识不能代替转换后权重校验。

下表每行同进程两图，ABBA 两次，每侧四次。512 取固定留出样本，容量 1024、
最多八槽、实际单请求；2046 为固定合成检索输入，容量 4096，单槽 FP16 分页。
这两种输入每侧分别计 252 和 188 个生成间隔。按路径逐项比较，不跨行计算提速。

| 记录 | 配置 | 输入+输出 | 对照解码 | 候选解码 | 每次接受/提议 |
|---|---|---:|---:|---:|---:|
| scale4 | W4 K1 显式激活尺度融合 | 512+64 | 32.7454 | 32.9524 | 29/34 |
| shared | W4 K1 共享专家联合投影、预排布和激活 | 512+64 | 32.6053 | 33.9478 | 29/34 |
| scale8 | W8 K3 显式激活尺度融合 | 512+64 | 39.8024 | 41.2706 | 35/80 |
| paged4 | W4 K1 分页组合 | 2046+48 | 26.1527 | 28.1972 | 20/27 |
| paged8 | W8 K3 分页组合 | 2046+48 | 29.1041 | 33.6879 | 26/63 |

## 同步批处理

第 i 行取同一输入的前 512−48i 个 token，从 0 起，每行输出 32 个。聚合解码
= 31×B / (最晚末 token 时间−最早首 token 时间)。两笔 B8 均列，不是单请求速度或在线并发。
old 为早期实现，sync 去掉重复广播，kit 含路由与尺度融合等，packed81 另开打包预填充
及尺度复用。不同进程和版本只列历史，不推断单项因果。

| 记录 | TP / K | B1 | B2 | B4 | B8 解码两次 | B8 generate 两次 |
|---|---|---:|---:|---:|---:|---:|
| old40 | 1 / 0 | 18.980 | 34.053 | 57.646 | 90.148 / 90.975 | 25.851 / 25.912 |
| old41 | 1 / 1 | 29.494 | 42.197 | 64.247 | 89.032 / 90.685 | 25.846 / 25.987 |
| old80 | 2 / 0 | 21.692 | 36.299 | 63.025 | 103.286 / 103.412 | 41.217 / 41.226 |
| old83 | 2 / 3 | 34.652 | 44.624 | 63.557 | 86.896 / 88.251 | 38.408 / 38.601 |
| sync83 | 2 / 3 | 35.081 | 45.000 | 63.509 | 86.758 / 88.938 | 38.426 / 38.814 |
| sync81 | 2 / 1 | 30.899 | 47.231 | 76.042 | 113.045 / 118.663 | 42.570 / 43.304 |
| kit41 | 1 / 1 | 34.808 | 48.794 | 72.427 | 96.288 / 98.730 | 26.296 / 26.479 |
| kit81 | 2 / 1 | 43.115 | 64.631 | 99.116 | 149.155 / 150.742 | 46.677 / 46.946 |
| packed81 | 2 / 1 | 43.237 | 64.575 | 99.839 | 149.223 / 150.885 | 56.422 / 56.663 |

同批实验另测 512+64 各两次：sync83 30.684、sync81 29.008、kit81 40.697、
packed81 40.878。与 512+32 的 B1 或 scale8 不能替换。W4 的 B8 强制续写有三行与
小批的输出不同，W8 的 K1 和 K3 也出现过完整输出摘要不同。

## 长窗与预填充

2026-12-26，另一套 nightly，镜像 ID
`c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add`，
CANN 9.3.0.P036，单槽 K0，FP16 KV，ACLGraph 解码，关闭前缀缓存。
B0 为重复合成输入，每臂预热后两次、固定输出 32。base 按 256 行提交，
whole 按请求合并完整 WY 块，joined 另合并部分投影。W4 展开缓存 12 层，
容量 8192；W8 容量 16384。standalone 是 W8 独立 61 文件目录及新编库复测，
非独立重新量化。表内均为同一行实际测量的输入和解码速度。

| 配置 | 输入 | base 输入 | 候选输入 | 候选 TTFT 秒 | 候选解码 |
|---|---:|---:|---:|---:|---:|
| W4 whole | 4096 | 1146.56 | 1158.12 | 3.537 | 16.13 |
| W4 whole | 7936 | 1123.65 | 1135.11 | 6.991 | 16.10 |
| W8 joined | 4096 | 1939.53 | 1973.72 | 2.075 | 19.16 |
| W8 joined | 7936 | 1800.60 | 1827.87 | 4.342 | 18.60 |
| W8 joined | 16320 | 1687.39 | 1718.96 | 9.494 | 19.12 |
| W8 standalone | 4096 | 不配对 | 1967.64 | 2.082 | 18.92 |
| W8 standalone | 7936 | 不配对 | 1832.65 | 4.330 | 18.50 |
| W8 standalone | 16320 | 不配对 | 1720.66 | 9.485 | 18.91 |

W4 TP1 单请求长窗另用实验副本、不同显存策略和容量。每行仅一次自然停止的结构化长题，输出含停止符。
未做窗口截断，非通用长文质量结论。96K 是边界验证，不表示可再生成 4K。

| 记录 | 容量 | 输入+输出 | TTFT 秒 | 输入 | 解码 |
|---|---:|---:|---:|---:|---:|
| qsa-live80 | 82432 | 81920+260 | 89.785 | 912.41 | 15.47 |
| qsa-ledger80 | 83968 | 81920+1120 | 89.994 | 910.29 | 15.42 |
| qsa-docs96 | 98816 | 98304+260 | 111.451 | 882.04 | 14.65 |
| qsa-order96 | 98816 | 98304+260 | 111.405 | 882.40 | 14.78 |

## 未通过的门槛

- GSM8K 固定 64 题、K0、至多 512 输出，严格终值 W4 63/64、W8 58/64。
  W8 有两条截断；这是抽样回归，不是 BF16 非劣、完整测试集或 MTP 质量证明。
- W4 改变投影、分块或多轮历史计算方式可能改变答案。66053 输入的币种修订题出现过
  USD/GBP 分歧。已有恢复实验不能证明任意会话一致；未开放自动前缀缓存。
- W4 96K 观测到整芯空闲仅约 2.2 GB，不承诺峰值、多请求容量或长稳。
  历史长窗路径未包含在本次预览交付；服务并发及上游集成仍须独立验收。

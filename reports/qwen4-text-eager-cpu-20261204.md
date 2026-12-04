# Qwen4Moe 最小纯文本 Eager Adapter：CPU 验证

2026-12-04。仅用于本地 CPU 合成输入验证；不是模型加载交付、vLLM 注册、NPU 实现或性能/精度结论。

## 复用边界

| 分类 | 资产 | 本次处理 |
|---|---|---|
| 直接复用 | `loader_contract.py` 的 `map_qwen4_ple_tensor`、`qwen4_ple_hash_metadata`；`ple_mmap.py` 的 `qwen4_ngram_row_ids`、`LazyPleEmbedding` | PLE 权重 binding 按 canonical mapper 定位；hash metadata 从既有函数取得；PLE lookup 逐行调用既有 hash 和 lazy table。PLE 三个 I64 buffer 与配置推导值不一致时拒绝。128 shard 仍由 LazyPleEmbedding 提供，不加载到模型参数中。 |
| 借用结构 | `artifacts/wy-compressed-20261115/source/ops/fla/chunk_gated_delta_rule.py`、`experimental/pr17640_gdn_adapter.py` | 只核对 GDN 输入/状态接口和 chunk/recurrent 计算语义；没有导入或加载依赖 vLLM/Ascend op 的模块，也没有声称复用 WY/设备核。CPU 路径使用独立逐 token FP32 recurrent 递推和 depthwise causal convolution。 |
| 借用结构 | `tools/qwen38_qsa_probe.py` | 只参考 Q/K/V、页表和选择参数的概念边界。探针依赖 `torch_npu`、设备和自定义 op，未导入；主 KV CPU paged gather 与 indexer 压缩/选择均重写，主 KV 长度不受 2048 selection budget 截断。 |
| 借用结构 | `runtime/vllm_ascend/models/qwen4_exp/grouped_expert_dispatch.py`、`moe.py` | 只沿用按专家分组、offset 边界、route 再组合的组织方式；不导入量化/310P 代码。 |
| 重写 | `runtime/vllm_ascend/models/qwen4_exp/weight_mapping.py` | 不复用。它处理量化/Qwen4Exp 权重布局，不是本 BF16 CPU eager 参数 binder；当前非 PLE 权重绑定尚不在范围内。 |
| 重写 | QSA、GDN、MoE、HC CPU 数学及模型状态 wiring | 使用 BF16 模块、FP32 router/recurrent 运算、FP16 GDN/QSA cache 边界；为 CPU 对照编写，不含 TP/EP 切分。 |

## 数值核验

- GDN：T=6 分成 3+3 与逐 token 执行逐位相同；另与独立矩阵递推核对。FP32 state/output 递推比较使用 `rtol=2e-6, atol=2e-7`，容纳 FP32 乘加/归约顺序的少量 ULP 差异；BF16 投影输入和最终 BF16 输出单独逐位比较。该界限仅对当前小型合成向量成立。
- QSA：小于 2048 预算时与逐 query full causal attention 对照；2051/2052 附近验证选组变化、尾部和主 KV 完整保留，并使用非顺序 logical page table。对选组输出使用 FP16 KV 量化后的 reference，`rtol=0.008, atol=3e-5`；不代表任何硬件 kernel 误差。
- MoE：对每 token 暴力稳定排序 top-8、逐专家计算及 route 加权，与 grouped/combine 对照；覆盖并列、空专家和 `M=0`。
- HC：4 分支 norm/mix/inject 与显式逐分支公式对照。
- PLE：调用既有 hash/table 合同；验证 EOS 历史重置、layers.1 位置、delta 在 attention HC mix 前加入、非法层号/缺表/坏状态报错，错误发生时不推进 PLE state。
- 模型：单次 prefill 与 prefill+decode 两种路径逐位相同，分别覆盖无 PLE 和 synthetic PLE；同模型同输入重复运行逐位相同，caller-owned RequestState 之间不串扰。

## 限制

- 所有运行均在 `torch 2.10.0+cpu` 本地离线镜像中完成；没有挂载或使用 NPU、没有导入 `torch_npu`/`vllm`、没有联网或读取权重。
- adapter 模块参数是合成初始化；PLE 仅提供 mapper 绑定/元数据核验，实际大 shard 必须由已有 LazyPleEmbedding 提供。本次没有实现完整 checkpoint loader，也没有验证真实 checkpoint metadata payload。
- QSA 是 eager 稠密 CPU 参考，不是稀疏 kernel；逻辑页大小仅供本地测试。GDN 是朴素递推，不是 WY/chunk 优化实现。
- TP=1、EP=1、单请求、无 padding、纯文本、MTP0；不含 multimodal、长上下文容量、并发、性能、显存、设备精度或服务重启结论。
- PLE mmap/MADV_RANDOM 内存策略仍是候选；本实现不作策略结论。

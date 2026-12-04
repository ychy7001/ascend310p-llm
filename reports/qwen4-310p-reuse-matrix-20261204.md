# Qwen4-35B-A3B / Qwen3.8 双 310P 复用矩阵

日期：2026-12-04（Asia/Shanghai）
范围：只读源码、文档、既有结果比较；不下载权重，不跑容器或设备，不改已有文件。

## 结论摘要

- Qwen4 的 310P 首版不必重做 GDN chunk/recurrent 数学、QSA 稀疏注意力内核、G128 MoE 乘法内核或单请求预算修复；但这些只代表底层代码/算法有复用面，不代表 Qwen4 model wrapper、权重映射、dtype 或 cache wiring 已兼容。
- Qwen38 与 Qwen4 的主要形状变化是：36→30 个 linear-attention 层、12→10 个 full-attention 层；GDN V head 48→32；full-attention Q head 24→16；MoE expert 512→256、top-k 10→8、intermediate 640→512；HC low-rank 320→256。QSA indexer 的 4/1/128、budget 2048、compress ratio 4 不变。形状和参数来自 Qwen38 checkpoint metadata / 既有测试，以及 [feasibility 报告](/home/ychy/workspace/ascend-lab/reports/qwen4-310p/feasibility-20261204.md:106)；不是把 `qwen4_exp` 源码当作目标模型。
- 首版应为 TP2/EP2、纯文本、BF16 权重、MTP0、eager、单请求、短上下文；PLE 用 Qwen38 的 file-backed lazy mmap 路径。目标权重估算在 PLE 主机侧、MTP 关闭后为 32.6117 GiB/die，PLE 另需约 38.1870 GiB host storage。前者是权重估算，不含运行时峰值；后者不能用整表 host allocation 填入约 31 GiB RAM 的机器。
- 第一个阻塞项不是 1M context，也不是 GDN kernel：是 `Qwen4MoeForConditionalGeneration` 的 module tree、checkpoint namespace 到 TP2/EP2 参数的 loader contract，以及 PLE `ple_layer_ids=[2]` 对应 checkpoint `layers.1` 的映射。当前应先做 CPU-only config/header/module contract，再决定设备 smoke。

## 对象与证据口径

本文区分三个对象：

1. **qwen38**：Qwen3.8-Flash-Next checkpoint、OpenSensor 固定源码 `vllm-ascend@ffa980c1` / `vllm@3ab5dda29`，以及本仓库记录的双 310P 实验。其结构元数据只从 `results/qwen38/tp2-feasibility-20261018/community-config.json` 读取；运行能力只从 qwen38 自己的日志、门禁、补丁和文档得出。
2. **Qwen4 目标**：`Qwen4MoeForConditionalGeneration` / `qwen4_moe`，只采用 feasibility 报告已核验的 config 与 safetensors header 事实。没有完整目标权重的 NPU 加载或运行。
3. **`qwen4_exp` 参考代码**：`/home/ychy/workspace/reference/inkling2-vllm-ascend-main` 与配套 vLLM checkout，是另一个代码快照；仅用于补足实现符号/接口细节。其 model class、tensor namespace、shape 或测试结果均不替代 qwen38 实测，也不证明 Qwen4 目标可用。两个本地 HEAD 分别为 `663bdb277747337ebeb0acc5ae479aff5f58b82e`（Ascend）、`8c97cff059fc0d142cbc4acef9fbba62c0e08aed`（vLLM）。

证据标签含义：**source-code verified** = 代码 / 符号可见；**documentation verified** = 文档或 config/header 记载；**issue-PR-commit evidence** = 固定提交 / PR / issue 的范围证据；**experimentally verified** = 仅所指 qwen38 实验通过；**hypothesis-inference** = 根据形状、源码或容量推断，尚未在目标 Qwen4 上验证。四类矩阵中的估算是文件数 / 需对齐的接口数，不是人日。

表格中 `.../` 仅省略参考 Ascend 根目录 `/home/ychy/workspace/reference/inkling2-vllm-ascend-main/vllm_ascend`；例如 `.../_310p/attention/gdn_310.py` 对应该根目录下的完整路径。

## 复用矩阵

### 可以直接复用

| 模块 | Qwen4 目标契约 vs qwen38 已有实现 / 差异 | 可直接复用边界 | 改动估计 | 证据 |
|---|---|---|---|---|
| GDN chunk 与 recurrent 算子内核 | Qwen38 TP2 实测局部为 QK/V=`8/24`、D=128、FP32 recurrent state；Qwen4 全局为 `16/32/128`，同一 TP2 切分若成立则局部 `8/16/128`，state shape 推测为 `[num_states,16,128,128]`，QK:V 比从 1:3 变 1:2。310P chunk 代码 `CHUNK_SIZE=64`，head expansion 要求 V/QK 是整数倍；state contract 为 `[num_states,Hv,Dv,Dk]`。Prefill chunk、Decode recurrent 两条路径分开。 | 不改 AscendC chunk/recurrent 数学内核；保留 64-token chunk。只直接复用内核层，不包括模型投影、metadata builder、dtype cast 或 state allocator。Qwen4 的 BF16 checkpoint 与 310P 算子输入 dtype 必须另验。 | 0 个 kernel 文件 / 0 个 kernel ABI；wrapper 单列于下一类 | qwen38 geometry：`docs/qwen38/gdn-causal-mask-bug.md:7-17`；固定源码符号：`vllm_ascend/_310p/ops/fla/chunk_gated_delta_rule.py::CHUNK_SIZE`, `::_expand_qk_to_v_heads`, `::chunk_gated_delta_rule_310`（固定 commit raw 源码读取成功）；state / Prefill：参考快照 `.../_310p/ops/fla/chunk_gated_delta_rule.py:470-579`；Decode：`.../_310p/attention/gdn_310.py:267-320`。**source-code verified（内核通用性）+ experimentally verified（仅 qwen38）+ hypothesis-inference（Qwen4 接口适配）** |
| GDN 因果掩码修复 | qwen38 在 T≥64 的 Prefill 出错，T=64/70/128/256 于 token 56 暴露；修复同时改 `InitCausalMask()` 和 64-token epilogue。Qwen4 若仍走相同 `chunk_fwd_o_vllm` kernel，就有相同风险。 | 可把 `gdn-causal-mask-vector.patch` 的两个 AscendC hunk 原样移植到相同源文件；不需要模型参数适配。先确认目标 OPP 选中该 kernel，再以掩码探针和 Prefill 数值门禁验证。 | 2 个 C++ 文件 / 0 个模型接口 | `patches/qwen38/gdn-causal-mask-vector.patch:1-66`；根因与验证 `docs/qwen38/gdn-causal-mask-bug.md:43-75`。**experimentally verified（qwen38）+ hypothesis-inference（Qwen4 是否选同 kernel）** |
| 单请求 compact state 预算 | qwen38 worker 漏算 `max_num_reqs=1`、无 live-lane map 时的 compact Mamba 状态预算；补丁在 worker 的 compact state 判定纳入该分支。Qwen4 首版同样计划单请求、Prefix Cache 关闭；GDN 状态大小会随 V heads 变化。 | 同一 worker 基线可原样移植预算判定补丁；模型实际 state bytes / block 仍由 Qwen4 state shape 计算，不能复用 qwen38 的字节数。 | 1 个 Python 文件 / 0 个模型接口 | `patches/qwen38/compact-single-request-budget.patch:1-20`；qwen38 修复门禁 `docs/qwen38/bring-up.md:68-70`。**source-code verified + experimentally verified（qwen38）+ hypothesis-inference（Qwen4 state planner）** |

### 修改接口后复用

| 模块 | Qwen4 目标契约 vs qwen38 已有实现 / 差异 | 需改接口与层次 | 改动估计 | 证据 |
|---|---|---|---|---|
| 模型注册 / 权重 loader | 目标 class 是 `Qwen4MoeForConditionalGeneration`，权重前缀 `model.language_model.layers.*`；qwen38 是另一个模型与 checkpoint contract。目标包含 40 层 mixed-attention、HC、MoE、PLE、独立 `mtp.layers.0`，而不是把现有 qwen38 model class 改几个 head 数。 | 新增目标 model registration / text-only wrapper；定义目标 tensor 名到参数映射、TP2/EP2 slicing、BF16 参数、MTP skip、vision skip；先保证 config-only tree 和 header-only loader dry-run。 | 5-8 个 Python 文件 / 6-9 个接口（config、class registration、weight mapping、TP、EP、MTP skip、vision skip、layer dispatch 等） | 目标 tensor namespace / shapes：feasibility `:141-148`；当前 upstream 检查范围：feasibility `:69-81`。**documentation verified + issue-PR-commit evidence；所需改动为 hypothesis-inference** |
| GDN model glue / state metadata | 两边都是 Gated Delta Rule，conv kernel=4、K/V head dim=128；qwen38 36 层、V=48，Qwen4 30 层、V=32。`gdn_310.py` 的 `_forward_core` 负责取 metadata / cache / state indices 并分流 chunk Prefill 与 recurrent Decode。qwen38 探针 state 为 FP32；独立 qwen4_exp 参考快照的 wrapper `get_state_dtype()` 返回 FP16，而 chunk scratch state 是 FP32，buffer dtype 与 accumulation dtype不能混为一谈。Qwen4 state dtype 仍须由目标模型 contract 确认。 | 新 wrapper 接目标 `linear_attn.*` 权重与 projection layout；对齐 TP 后 q/k/v/beta/g head maps、conv/SSM cache shape、state dtype 与 metadata。确认 BF16→310P op dtype 转换；独立参考快照的 `_require_ascend_chunk_ops()` 要求 q/k/v 为 FP16，若目标 pinned kernel 同样如此，则需在 operator boundary 显式转换并验证精度。 | 2-4 个文件 / 4 个接口（projection、head mapping、state/cache、dtype） | qwen38 实测 geometry / FP32 state：`docs/qwen38/gdn-causal-mask-bug.md:7-9`；目标 shape：feasibility `:108-110,143`；实现符号：固定路径 `.../_310p/attention/gdn_310.py::AscendGatedDeltaNetAttention310._forward_core`；参考代码 `.../attention/gdn_310.py:57-64,92-115,267-320`、`.../ops/fla/chunk_gated_delta_rule.py:204-214,539-547`。**source-code/documentation verified + hypothesis-inference** |
| QSA / full attention / C16 | qwen38：24Q/2KV/256，TP2 实测 12Q/1KV；Qwen4：16Q/2KV/256，TP2 预期 8Q/1KV。Indexer 两边均为 4 query / 1 KV / dim128，budget 2048、compress ratio 4；Qwen4 full-attention 层 10、qwen38 为 12。 | 可沿用 qwen38 的 `qsa_sparse_attention_v310` kernel 和 C16 作为起始 block size；要改 Q projection / indexer 权重映射、local Q-head count、层选择及 QSA/indexer cache-group metadata。C16 只复用页大小参数，不等于可复用物理 KV 容量或 indexer cache 布局。 | 3-6 个文件 / 5-7 个接口（Q heads、KV heads、indexer weights、selected-token metadata、main/indexer cache groups、layer map） | qwen38 CPU TP2 与 310P gate：`results/qwen38/tp2-validation-20261018/README.md:48-52`；原生算子名：`results/qwen38/tp2-validation-20261018/README.md:10`；配置参数：`results/qwen38/tp2-feasibility-20261018/community-config.json:27-35`；目标：feasibility `:108-114,144`；qwen4_exp 仅作 dispatch 接口参考：`.../models/qwen4_exp/qsa.py:833-936`, `.../attention_dispatch.py:165-238`。**experimentally verified（qwen38 形状）+ source-code verified（参考 dispatch）+ hypothesis-inference（Qwen4 cache ABI）** |
| PLE / N-gram 存储和索引 | qwen38 约 95.3679 GiB 浮点 PLE，约 31 GiB host RAM；`AscendPLELazyShardEmbeddingMethod` 对 Safetensors 行按需 mmap，不分配整表 host tensor，页缓存仍是真实占用。qwen38 metadata 明列 `heads_per_ngram=8`、base vocab 20M、128 parts；Qwen4 为 20.50B 参数 / 38.1870 GiB、128 shards、每 shard `[1250028,128]` BF16、base vocab 10M，且 header 有自己的 ngram offsets / vocab sizes / multipliers metadata。不能假设 Qwen4 也采用 8 heads 或相同 hash / row 编号。target `ple_layer_ids=[2]` 与 key `layers.1.ple` 的对应要由官方 module construction 证明，不能擅自认定 off-by-one。 | 复用 qwen38 的 file-backed mmap 生命周期、行读取、有限页驻留的策略；重写/适配 Qwen4 key→shard、N-gram ID / offset / vocab metadata、target layer mapping、TP2 shard ownership。不要把 qwen4_exp `AscendPLEHostEmbedding` 当作 mmap：其 `allocate_embedding_weight()` 以完整 `(num_embeddings, embedding_dim)` 分配 `HostUvaBuffer`；38.19 GiB 超过已知 31 GiB host 的情况下不可直接照搬。 | 3-5 个文件 / 4-6 个接口（tensor naming、layer ID、shard row map、N-gram IDs、host lookup） | qwen38 lazy mmap / page cache：`docs/qwen38/bring-up.md:31-39`；qwen38 ngram fields：`results/qwen38/tp2-feasibility-20261018/community-config.json:28,31-35,108-110,138`；target PLE keys / shards：feasibility `:118,133,147,196,204-214`；qwen4_exp dense host allocation：`.../models/qwen4_exp/ple_embedding.py:91-120`。**documentation/source-code verified + hypothesis-inference** |
| MoE / G128 W4A8 / EP2 | qwen38：512 experts、top-10、hidden2560、intermediate640；EP2 每 rank 256 experts，完整 qwen38 TP2/EP2 serving 通过。Qwen4：256 experts、top-8、hidden2048、intermediate512、shared expert；TP2/EP2 若均匀 EP，每 rank 128 routed experts。G128 算术对齐未破：2048、512、1024 均为 128 倍数；但 Qwen4 header 是 BF16 `[256,1024,2048]` / `[256,2048,512]`，不是 qwen38 已验证的原生 packed G128 W4A8。 | 首版保留 BF16 权重的加载 / fused MLP 合同，确认 target 的 gate-up packing、shared expert 和 router / EP map。若后续转 W4A8，复用算子和 group-128 乘法入口，但须新增目标量化/pack/scale loader、精度门禁；不能把 qwen38 checkpoint 的 OPP / scale metadata 直接用于 Qwen4。 | BF16 首版 3-5 个文件 / 4-6 个接口；启用 W4A8 再加 2-4 个文件 / 2-3 个量化接口 | qwen38 几何与 native layout：`results/qwen38/tp2-feasibility-20261018/README.md:25-38`；其专家 / fused MLP：`results/qwen38/tp2-validation-20261018/README.md:42-57`；target tensor shapes：feasibility `:115-116,145`；310P `apply_moe_mlp()` 只保证 fused SiLU/SwiGLU 入口：`.../_310p/fused_moe/moe_mlp.py:22-42`。**experimentally verified（qwen38）+ source/documentation verified + hypothesis-inference（Qwen4 route/grouping）** |
| HC / Gated Residual | qwen38 checkpoint metadata 为 4 branches、low-rank 320；Qwen4 为 4 branches、rank 256，hidden size 2560→2048，target 权重是 `attn_hyper_connection.*` / `mlp_hyper_connection.*`。两者有同类残差混合，不是同一组参数形状。 | 保留 qwen38 已有 HC 语义/310P 路径；按 target branch/rank 解析 HC 权重、down/up/gate 切片和注入 layout。核对 target 算法中 norm、gate、injection 的顺序与投影 dtype。qwen4_exp `hc_fused.py` 只补充 CANN `TextGatedResidual` 的调用合同，不能当作 target shape 已验证。 | 2-4 个文件 / 3-4 个接口（weight loader、rank split、branch layout、operator dtype） | qwen38 metadata：`results/qwen38/tp2-feasibility-20261018/community-config.json:25-26,30`；qwen4：feasibility `:117,146`；参考 CANN wrapper：`.../models/qwen4_exp/hc_fused.py:17-96`。**documentation/source-code verified + hypothesis-inference** |
| 运行时：C16、graph_params、HCCL buffer | qwen38 的 Graph 是 breakable ACL Graph，`mode=0`, `FULL_DECODE_ONLY`, capture `[1]`；只捕获单 token Decode，Prefill、PLE host lookup、动态 QSA selection 在图外。首版 Qwen4 定为 eager；qwen38 曾需将 PG HCCL buffer 从默认 200 MiB 降到 64 MiB。 | 先用 C16、单请求、Prefix Cache off、MTP0、auto profile、eager；C16 重新测物理 blocks。HCCL buffer 补丁可移植其 `get_default_buffer_config()` 机制，但建议将 `QWEN38_HCCL_BUFFER_MIB` 改为中性 env，64 MiB 只作候选。Graph 等 eager / cache / QSA 门禁通过后再单独加配置，不复制 qwen38 图捕获成功结论。 | 1-3 个文件 / 3 个配置接口（cache block、PG buffer、graph capture）；若仅 eager 首版，不需 Graph 算法改动 | qwen38 graph 参数和图外路径：`docs/qwen38/bring-up.md:86-99`；C16 基线：`results/qwen38/decode-graph-20261018/README.md:8-14`；HCCL hunk：`patches/qwen38/hccl-buffer-experiment.patch:1-14`；target 首版要求：feasibility `:263-275`。**experimentally verified（qwen38）+ hypothesis-inference（Qwen4）** |

### 需要重新实现

| 模块 | 为什么现有实现不能原样改 | 必须新增的部分 | 改动估计 | 证据 |
|---|---|---|---|---|
| Qwen4Moe model adapter / checkpoint namespace | qwen38 成功路径和 qwen4_exp reference 均不是 `Qwen4MoeForConditionalGeneration` 的目标 tensor tree。Target 有 `model.language_model.layers.*`、独立 MTP namespace、vision wrapper、与目标专属的 HC / MoE / PLE tensor names；直接改 qwen38 class 会把模型语义与 qwen4_exp/Qwen4Moe 混在一起。 | 新的 model registration、decoder layer dispatch、text-only wrapper 和 loader shim；保留 upstream canonical model forward，310P 只替换 backend / kernel binding。MTP 与 vision 首版显式跳过。 | 5-8 个 Python 文件 / 6-9 个 loader/model 接口 | feasibility `:9,141-148,154-162,245-252`。**documentation verified；实现规模为 hypothesis-inference** |
| Qwen4 PLE index / shard adapter | 只沿用“128 shards”不够：20M→10M base vocab、embedding width 2560→128、target 128 个 `[1250028,128]` shard 和三组 ngram metadata 的 row/key contract 不同。未经验证地复用 qwen38 或 qwen4_exp indexer，可能能读文件但查错行。 | 目标 config / Transformers reference 驱动的 N-gram ID、offset、vocab metadata 解析；精确实现 `layers.1` 与 `ple_layer_ids=[2]` 的 namespace 绑定；TP2 header-only shard mapper 与 deterministic row lookup。复用 mmap storage backend，不重做通用 mmap。 | 2-4 个 Python 文件 / 3 个数据语义接口 | feasibility `:141-148,198-214`；qwen38 lazy mmap `docs/qwen38/bring-up.md:37`。**documentation verified + hypothesis-inference** |
| BF16→G128 W4A8 转换（仅若首版后要量化） | qwen38 的 G128 W4A8 是特定非对称 packed 格式，磁盘 INT8 offset 会在 loader 中转 FP16 并增加 weight_sum；Qwen4 header 当前是 BF16 矩阵。仅因尺寸可被 128 整除，不能推出量化格式 / scale semantics / 精度相同。 | 新 converter / packer、量化参数与 loader、目标权重对照及模型级精度门禁。首版不用这条路径；BF16 PLE-host 方案优先。 | 3-6 个文件 / 2-4 个量化接口 | qwen38 native format 与 per-channel OPP 失败：`results/qwen38/tp2-feasibility-20261018/README.md:34-38`、`results/qwen38/tp2-validation-20261018/README.md:54`；目标 BF16 / shapes：feasibility `:121,145`。**experimentally verified（qwen38 格式）+ hypothesis-inference（Qwen4 量化）** |

### 等待官方上游支持

| 模块 | 等待范围与原因 | 当前可做 / 不宜自造 | 改动估计 | 证据 |
|---|---|---|---|---|
| Qwen4Moe canonical forward / state-dict mapping | feasibility 检查的 vLLM-Ascend snapshot 未含 Qwen4 runtime class；PR `#24591` 范围是 frontend / PLE Engram config，不是 310P serving。需要官方/上游的目标 module tree 和 checkpoint key 语义，避免用 qwen4_exp 参考代码猜 Qwen4。 | 等 canonical model code 合入后，写独立 310P backend adapter；当前可先做 CPU-only config/header contract，不应自造 target 的模型数学。此项等待不等于等待上游提供 310P kernels。 | 0 个上游文件；本地 adapter 后续预计 5-8 个文件 / 6-9 个接口 | feasibility `:69-81,94-96`；issue/PR 范围是 feasibility 报告于 2026-12-04 核验的快照。**issue-PR-commit evidence** |
| MTP、视觉、1M context 专项和 Qwen4 Decode Graph | qwen38 成功配置是 MTP0、文本、16K；它没有证明 qwen38/ Qwen4 的 MTP、视觉或 1M 可运行。target MTP 本身约 0.86B，且 1M cache / prefill / scheduler / host PLE 带宽都未测。 | 首版排除 MTP/vision/Graph/1M。待 canonical upstream model/cache group contract 后，逐项做真实权重、精度、显存、调度和性能门禁；避免在未有 eager Qwen4 基线前造 speculative / 1M 优化。 | 首版 0 文件 / 0 接口；后续依具体上游 contract 估算 | feasibility `:119-120,134,254-261,288-297`；qwen38 长上下文范围 `results/qwen38/long-context-20261018/README.md:15-30`。**experimentally verified（qwen38 长上下文）+ hypothesis-inference（Qwen4）** |

## 长上下文与容量判断

1. **16K/32K 结论不可直接迁成 Qwen4 的长度规格。** qwen38 在 `max_model_len=32768` 能加载、capture、跑 smoke，但 32256+128 请求为 `Waiting=1 / Running=0 / KV usage=0%`；当时物理 attention blocks 仍约 578/584。16K 的三次实测只证明该 Qwen38 权重、量化、C16、batch256、单请求组合可服务 16K，不证明另一个模型的可调度长度。证据：`results/qwen38/long-context-32k-20261018/README.md:5-15`、`long-context-20261018/README.md:15-30`。
2. **QSA budget=2048 不是“1M 只存 2048 token”的容量证明。** 它约束 indexer/选择预算；主 K/V、indexer 的打分缓存、压缩分组、page table、Prefill 暂存和 scheduler 是否保留全量/压缩 token，必须看目标 cache implementation。qwen38 的 2048/4 QSA 同样不能避免其 32K 请求不调度。**source/documentation verified（参数）+ hypothesis-inference（容量语义边界）**。
3. **KV 仅作量纲下界，不作可行性结论。** 若 Qwen4 10 个 full-attention layer 对 1,048,576 token 均保存 BF16/FP16 原始 K/V、TP2 将 2 KV heads 各分 1 个到每 die，则 raw main KV 约 `10 × 2(K,V) × 1 head × 256 × 2 bytes × 1,048,576 = 10 GiB/die`。加 feasibility 的 32.6117 GiB/die 常驻权重约为 42.6117 GiB，单 die 48 GiB 只余约 5.39 GiB 给 indexer cache、GDN / PLE runtime state、workspace、HCCL、图池、碎片和加载峰值；backend 若采用稀疏/压缩 cache 则实际值不同。此为 **hypothesis-inference**，不能推出 1M 必定能或不能运行。
4. **QSA 计算、PLE host 带宽和 scheduler 是独立门槛。** budget 限制选中 token 不免除长 Prefill 的 indexer 扫描与 metadata；PLE mmap 解决“整表不驻留 host”的分配问题，不保证冷随机访问吞吐；scheduler 还要把实际物理 cache blocks 和状态池换算成可调度 token。三项都需 Qwen4 单请求先行测量。

## 首版最小差异集（按依赖顺序）

1. **冻结模型对象和文本范围**：以 `qwen4_moe` config/header 作为唯一 target contract；固定 TP2/EP2、纯文本、BF16、MTP0、vision off、eager、短上下文。保持 `qwen4_exp` 只作为独立代码参考。
2. **CPU-only module / loader contract**：构造 40 层 mixed-attention tree；检查所有 target key/shape，明确 TP2/EP2 的 expert 与 attention slicing、LM head；跳过 MTP/vision；核实 `ple_layer_ids=[2]` 到 `layers.1.ple` 的映射。先不传完整权重或设备。
3. **接好 shared layer contracts**：先 GDN projection/state/dtype，再 QSA main/indexer cache groups，再 MoE router/experts/shared expert，再 HC rank/branch，然后 PLE 目标索引接入 file-backed lazy mmap。每层都用目标 metadata / CPU reference 验证形状和输出对齐。
4. **先过 host / 单算子和数值门禁**：GDN Prefill 必须含 T≥64 causal-mask 探针；QSA 使用 TP2 目标几何 Q8/KV1；MoE 覆盖 top-8 与 shared expert route；PLE 覆盖 128 shards 的首尾、乱序、重复行和 target ID 映射；HC 比较 reference output。所有 target 结果均待未来执行，本轮没有运行。
5. **双 310P eager smoke**：短文本、单请求、C16、Prefix Cache off、MTP0、自动 profile；PLE 用 mmap，初始可从 64 MiB HCCL PG buffer 作候选但应重新 profile，保留完整资源采样。通过后才扩大到 4K / 8K，再独立试 Graph 与长上下文。

## 第一个阻塞项与最短验证路径

**第一个阻塞项：Qwen4Moe 的官方 module tree / checkpoint-to-runtime loader contract 未建立。** PLE `layers.1` ↔ config layer id、GDN local heads/state dtype、QSA indexer/cache groups、HC rank weights、MoE expert slicing 都依赖这个 contract。单看某个算子通过不足以启动目标模型。此判断与 feasibility 报告中的第一个 blocker 一致，证据等级仍是 **hypothesis-inference**：feasibility `:277-286`。

最短验证路径：读取已核验的 config 与 safetensors index/header → 用官方 Qwen4Moe reference 构建 CPU-only dummy module tree → 对每个 key/shape 写 header-only TP2/EP2 loader map（尤其 PLE layer/shards）→ 用随机短输入对照官方 CPU forward 的 layer 输出 shape / 数值 → 只有该项通过，再安排双 310P 短 eager smoke。无需完整权重下载即可先验证前三步；当前任务不执行这条路径。

## qwen38 已踩坑与 Qwen4 风险

| 旧坑 / 实证 | Qwen4 再遇概率与处理 | 补丁能否移植 | 证据 |
|---|---|---|---|
| GDN causal mask：短 scalar `SetValue` 与 vector pipeline 混用，T≥64 token56 出错；只修初始化仍不够，必须同时修 epilogue。 | Qwen4 若使用同一 64-token `chunk_fwd_o_vllm` kernel，风险相同；跑 target GDN gate 时复用逐元素 0/1 mask probe，同时检查 output 与 final state。 | **可以直接移植两个 AscendC hunk**，前提是目标 OPP/kernel 源文件一致；若源变更，按语义 rebase。 | `docs/qwen38/gdn-causal-mask-bug.md:43-75`; patch `patches/qwen38/gdn-causal-mask-vector.patch:1-66`。**experimentally verified（qwen38）** |
| PLE host memory：qwen38 95.37 GiB 表大于约31 GiB RAM；mmap 不整表分配，但页缓存、冷盘和多 rank 重复读取仍耗资源。 | Qwen4 38.19 GiB 仍大于 31 GiB；使用文件 mmap，不用 dense HostUva 一次分配。性能必须量目标 ngram 的冷/热 lookup。 | 无独立 patch；**复用 qwen38 lazy mmap 机制，不复用 qwen4_exp dense HostUva allocation**。 | `docs/qwen38/bring-up.md:31-39`; feasibility `:196,204-214`; qwen4_exp reference `.../ple_embedding.py:91-120`。**documentation/source-code verified** |
| 32K scheduler：服务启动与 Graph capture 成功，但 32256+128 长请求一直等待、KV usage=0。 | Qwen4 配置宣称 1M 不代表物理 cache blocks；逐长度增加并读取物理 blocks / admission / waiting 状态，不能只改 `max_model_len`。 | **不适用代码补丁**；迁移失败边界和门禁方法，不迁移 16K/32K 数字。 | `results/qwen38/long-context-32k-20261018/README.md:7-15`。**experimentally verified（qwen38）** |
| HCCL buffer：只设 `HCCL_BUFFSIZE` 无效；固定 PG 200 MiB 导致 profile OOM，64 MiB 通过。 | TP2/EP2 同样会有通信 buffer 与 KV/workspace 争显存，但 Qwen4 路由负载不同，64 MiB 不是已验证最优值。 | **可移植 PG config hunk**；建议把 `QWEN38_HCCL_BUFFER_MIB` 改名为通用 env，重新做 profile，不要只保留环境变量。 | `docs/qwen38/bring-up.md:67,70`; `patches/qwen38/hccl-buffer-experiment.patch:1-14`。**experimentally verified（qwen38）** |
| Single-request compact budget / Prefix Cache：maxseq1 没有 live lane map 时旧 planner 漏掉物理→planner 换算；Prefix Cache 预留64状态槽也会压低 KV 预算。 | Qwen4 GDN head 数和层数不同，state bytes 不同；关闭 Prefix Cache、MTP0 后仍要确认 planner 将 compact states 和物理 KV 一起计入。 | **compact budget patch 可直接移植**到同一 worker API；Prefix Cache 的状态容量与字节数需重算。 | `docs/qwen38/bring-up.md:68-70`; `patches/qwen38/compact-single-request-budget.patch:1-20`。**experimentally verified（qwen38）** |
| 错误 OPP / 量化假设：per-channel OPP 不支持 qwen38 非对称 G128；offset 加载后转 FP16、weight_sum 增量也不能按磁盘体积估算显存。 | Qwen4 首版 BF16 避免提前引入未验证 W4A8；后续量化必须匹配目标权重协议，另做精度和容量门禁。 | qwen38 OPP/pack 不应无条件移植到 BF16 Qwen4；仅可复用 fused G128 compute substrate。 | `results/qwen38/tp2-feasibility-20261018/README.md:34-38`; `results/qwen38/tp2-validation-20261018/README.md:54`。**experimentally verified（qwen38）** |
| Decode Graph：本实验只捕获单 token Decode，较大 Prefill 为 NONE；PLE host / 动态 QSA 操作处在图外。 | 首版 Qwen4 eager；后续即便采用 `FULL_DECODE_ONLY` 和 capture `[1]`，也需验证 QSA metadata / PLE 生命周期 / HC state refresh，不能把 qwen38 4K Graph 结果当作 Qwen4 性能结果。 | graph_params 是配置经验，不需数学补丁；**参数可移植作起点，测试结果不可移植**。 | `docs/qwen38/bring-up.md:86-99`; `results/qwen38/decode-graph-20261018/README.md:8-14,57-65`。**experimentally verified（qwen38）+ hypothesis-inference（Qwen4）** |

## 限制与实际执行记录

- Qwen4 结构、公开 config 与 safetensors index/header 数量来自现有 feasibility 报告；本轮没有再次下载或读取完整权重。没有 target Qwen4 TP2 转换产物、真实 NPU tensor、loader 日志或 310P serving 结果。因此，Qwen4 兼容性、dtype cast、实际 HCCL/KV 余量、PLE 冷带宽、QSA cache layout 和 1M 调度均没有 **experimentally verified** 证据。
- qwen38 的 NPU 实验结论仅适用于其固定 checkpoint / vLLM commit / Ascend commit / OPP 和设备条件，不外推到 Qwen4。Qwen4Exp 的代码行号只提供实现参考；它不是 qwen38 的端到端证明，也不是 Qwen4 目标适配。
- 本轮无提交；没有新增任务文件或源代码文件；只新增本文。

关键只读命令与结果：

| 命令 / 操作 | 结果 |
|---|---|
| `mkdir -p reports`；随后用 `apply_patch` 新建目标 Markdown | 成功；只创建 `reports/qwen4-310p-reuse-matrix-20261204.md`。 |
| `git status --short --untracked-files=all`（ascend310p-llm） | 开始时工作区干净；生成本报告前未改已有文件。 |
| `git -C /home/ychy/workspace/ascend-lab status --short --untracked-files=all` | 发现该仓库已有多处修改 / untracked，包括 feasibility 报告；本轮仅读取，未改动。 |
| `nl -ba` 读取 `docs/qwen38/`, `patches/qwen38/`, `results/qwen38/` 与 feasibility 报告；`rg --files` 定位固定源码路径 | 只读；记录中引用了对应路径与行号。 |
| `git -C /home/ychy/workspace/reference/inkling2-vllm-ascend-main rev-parse HEAD`；`git -C /home/ychy/workspace/reference/inkling2-vllm-main rev-parse HEAD` | 分别为 `663bdb277747337ebeb0acc5ae479aff5f58b82e`、`8c97cff059fc0d142cbc4acef9fbba62c0e08aed`；只用于标识分离的参考源码快照。 |
| `curl -IsS --connect-timeout 3 --max-time 8 https://github.com` | HTTP/2 200，GitHub 页面可达。 |
| `curl -IsS --connect-timeout 3 --max-time 8 https://huggingface.co` | 3 秒超时；未访问模型权重。 |
| `curl -fsSL --connect-timeout 3 --max-time 10 https://raw.githubusercontent.com/opensensor/vllm-ascend/ffa980c1d0ac9f31cd1dbbd06cd4bd3286571032/vllm_ascend/_310p/ops/fla/chunk_gated_delta_rule.py \| nl -ba \| sed -n '1,220p'`；`curl -fsSL --connect-timeout 3 --max-time 10 https://raw.githubusercontent.com/opensensor/vllm/3ab5dda29acabea01f6a63d0806bdbbb4a27bde5/vllm/model_executor/models/qwen3_next.py \| nl -ba \| rg -n "class Qwen3|GatedDeltaNet|Qwen3NextAttention|QSA|Indexer|num_key_value_heads|linear_key_head_dim|chunk_size|expert"` | chunk 源码与 Qwen3Next MoE/model symbols 可读；没有保存文件。 |
| `curl -fsSL --connect-timeout 3 --max-time 10 https://raw.githubusercontent.com/opensensor/vllm-ascend/ffa980c1d0ac9f31cd1dbbd06cd4bd3286571032/vllm_ascend/_310p/attention/gdn_310.py \| nl -ba \| sed -n '1,340p'`；同一固定 commit 的 `https://raw.githubusercontent.com/opensensor/vllm-ascend/ffa980c1d0ac9f31cd1dbbd06cd4bd3286571032/vllm_ascend/_310p/fused_moe/moe_mlp.py` | 两个 raw 文件读取各在 10 秒内超时，未取得内容；相应说明只引用固定路径 / 符号及本地独立参考快照，不冒充已读到精确 pinned-file 行号。 |
| `git diff --no-index --check /dev/null reports/qwen4-310p-reuse-matrix-20261204.md` | 无尾随空格或 patch whitespace 错误；未跟踪新文件产生的 diff 状态按预期处理。最终 `git status` 仅列该报告。 |
| 浏览搜索查询（GitHub / vLLM Qwen4、Qwen3.8） | 只作来源定位；对比结论优先使用用户指定固定 commit、仓库本地证据和 feasibility 报告，未以搜索摘要替换固定版本事实。 |
| 测试 / 设备 / 容器 / 安装 / 权重下载 | 均未执行。 |

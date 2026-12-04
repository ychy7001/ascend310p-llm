# Qwen4Moe 文本 adapter：CPU 接口设计

2026-12-04。范围：目标 `Qwen/Qwen4-35B-A3B@c06f0c19d9411aba77f8d5948f69ae825c7161cb`，TP2/EP2、单请求、不含 padding、纯文本、MTP0、eager。**一个 decoder layer，两个互斥 attention 子模块；状态归请求，不归模型。** 本文不是 loader 实现、模型注册或设备 ABI 验收。

证据标记：**S** = **source-code verified**（可在所引源码定位）；**D** = **documentation verified**（固定 config、index、header 或仓库报告）；**H** = **hypothesis-inference**（本次接口决策，包括所有切分、dtype 桥接和状态布局，不声称设备已支持）。同一行的事实与决策分别标记。

位置缩写：`I` = `runtime/vllm_ascend/_310p/models/qwen4/adapter_interface.py`；`L`、`P` 为同目录 `loader_contract.py`、`ple_mmap.py`（`2034969`）。`M`、`C` 为 Transformers `v5.26.0/src/transformers/models/qwen4_moe/{modeling,configuration}_qwen4_moe.py`，本机已有副本 `/tmp/qwen4-loader-ple-20261204.3gjR5Z5m/{transformers_modeling,transformers_config}.py`；`cfg`、`idx` 为同一目录的 `config.json`、`index.json`。来源区分见 `reports/qwen4-loader-ple-20261204.md:33`；不把 `qwen4_exp` 当作目标实现。

## 1. 从 checkpoint 到模块

**H**：实现 `Qwen4Moe` 的文本 wrapper 保留 checkpoint 根 `model.language_model`，输出头在同级根 `lm_head`。下表除 PLE 分片外均为**同名直达**：完整路径的最后一个点之前是模块，之后是参数名；例如 `layers.0.mlp.experts` 的参数是 `gate_up_proj`，不是 `gate_up_proj.weight`。实际 binding 应按模块查 `get_parameter`，buffer 查 `get_buffer`；不得把非 PLE 名送入 PLE mapper，或用后缀模糊匹配。TP 切片只改变本地内容，不改变名字。

前缀 `Lₙ=model.language_model.layers.N`；下表的 `{a,b}` 各展开一个名字。`r=0,1`。各行“原名”是 **D**；“模块与 rank 处理”是 **H**，所引模型构造为 **S**。

| Checkpoint 原名（相对 `Lₙ`，除注明者） | 模块与 rank 处理 | 证据 |
|---|---|---|
| 根 `model.language_model.embed_tokens.weight`、`lm_head.weight` | 两个独立 `[248320,2048]`，沿词表各取连续 124160 行；embedding 还原全 H，logits 沿词表拼接。无绑权、无凭空新增 final norm。 | `idx:6`，`cfg:121`，`M:1585`、`:2603` |
| `linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,conv1d,norm,out_proj}.weight`；`linear_attn.{A_log,dt_bias}` | QKV 全局行按 `[2048,2048,4096]` 分段，**各段**切半再拼，conv 通道同序；Z 按 V 头切，b/a/A_log/dt_bias 各取 16 个，norm `[128]` 复制，out 按输入列切后归并。 | `idx:15`，`M:461`、`:545` |
| `self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight` | Q 投影 `[8192,2048]` 按 16 个 **(Q, gate)** 头块分，每 rank 8 整块，不能按“前半是所有 Q”拆；K/V 各取 1 头，o 按输入列切后归并，两个 norm 复制。 | `idx:722`，`M:1411`、`:1439` |
| `self_attn.indexer.{index_qk_proj,q_layernorm,k_layernorm}.weight` | `[640,2048]` 是 `4×128 + 1×128`；为使两 rank 得到同一选择，首版复制完整 indexer 及两个 `[128]` norm，不对单 KV 头再切。 | `M:1303`、`:1326`，`idx:714` |
| `mlp.gate.weight`、`mlp.experts.{gate_up_proj,down_proj}` | router `[256,2048]` 复制；专家按 axis 0 连续 EP，每 rank 128 个完整专家；gate/up 次序及本地 shape 见 §4。 | `idx:24`，`M:676`、`:698`、`:714` |
| `mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight`、`mlp.shared_expert_gate.weight` | shared 的 gate/up 按 intermediate 行各取 256，down 按列切，归并完整 shared 输出；标量 gate `[1,2048]` 复制。它不是第 257 个 routed expert。 | `M:651`、`:728`，`idx:27` |
| `{attn_hyper_connection,mlp_hyper_connection}.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight` | 每层两套独立参数；首版复制完整 HC，见 §6。 | `idx:11`，`M:1491`、`:1533` |
| 根 `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight` | 仅 mix，无 `block_inject_weight`。 | `idx:8`，`M:1500`、`:1592` |
| `ple.*`（仅 `N=1`） | **唯一例外由既有 `map_qwen4_ple_tensor(name,config) -> Qwen4PleTensorTarget` 决定**，直接消费 `target_module_path,parameter_name,kind,shard_index,row_start,row_stop`，不在 adapter 内再造映射。 | `idx:60`，`L:34`、`:184`、`:211`、`:223` |

**S/D**：`L:15`、`:154`、`:169`，`reports/qwen4-loader-ple-20261204.md:42`。PLE 的 `key_proj/value_proj/conv1d/norm_key/norm_query/norm_conv` 六个 `.weight` 保持同名；`ple_embedding.{layer_multipliers,ngram_heads_vocab_sizes,ngram_heads_offsets}` 是三个 I64 **buffer**。128 个 `.ple_embedding.ngram_embedding.shard_S.weight` 映到**同一个逻辑** `L₁.ple.ple_embedding.ngram_embedding` 的 `weight` 和不相交行区间；不是 128 个子模块，也不创建 dense Parameter。

**D/H**：固定快照共有 `40×(15 个通用键+9 个 attention 键)+137 PLE+5 个根键=1102` 个文本键，其中 1099 BF16、3 I64。`model.visual.*` 333 个、`mtp.*` 31 个显式排除并计数，不建模块；其余未知名、缺失名、层型与键不符、shape/dtype 不符均须拒绝。`idx:6`、`:1108`，审计方式见 §8。并不存在已经支持所有这些键的 Qwen4 loader；已落地映射只覆盖 PLE。

## 2. 一层的调用契约

**H**：真实接口见 `I:17`、`:55`、`:137`、`:144`。`Qwen4Moe.forward(step: TextStep, state: RequestState) -> Tensor` 返回 `[T,2048]` 最终 mixed hidden；`compute_logits(hidden: Tensor) -> Tensor` 输入所选 `U` 行，输出完整 `[U,248320]` FP32。`TextStep` 的 CPU token IDs 是词表内的整数，`start_pos == state.length`；prefill 可分块且 `T>=1`，decode 必须 `T=1` 且已有前序状态。位置严格是 `[start_pos,start_pos+T)`；phase 由调用者指定，不用 `T==1` 猜是否首次 prefill。词嵌入只做一次，四份相同 embedding 起步。单请求去掉 batch 维；streams 的 `[T,8192]` 是 branch-major `[T,4,2048]` 的展平视图。

**S/D**：`cfg:27` 的 `layer_types` 明列 40 项；full 层号（零基）`3,7,11,15,19,23,27,31,35,39`，其余 30 个 linear。`M:1522`、`:1547`、`:1660`：层内先加 PLE 增量（仅层 1），再 attention HC mix → attention → inject，再 **另一套** MLP HC mix → MoE → inject。第 40 层后模型级 mixer 合并为 H，不再注入。

**H**：`DecoderLayer.forward(streams, rope, step, state, ple) -> Tensor` 的输入/输出均 `[T,8192]` BF16。构造时按 `layer_types[N]` 严格二选一注册 `linear_attn: Gdn` 或 `self_attn: Qsa`；local 指 recurrent GDN，不是滑窗 QSA。按同一层号配 `GdnState` 或 `QsaState`；仅 `N=1` 必须传 `state.ple`，其余必须为 `None`。非法 tag/错配报错，不默认走 full。两分支拥有不同投影和状态，分开定义 attention 方法，但不派生两个 decoder 类，避免重复 PLE/HC/MoE 顺序。RoPE 由模型算一次：单请求文本位置，cos/sin 各 `[T,64]`，full 与 indexer 共用，GDN 不消费。`I:72`、`:89`、`:140`；`M:1071`、`:1322`、`:1627`。

**H/S**：`Gdn.forward(hidden,step,state) -> Tensor`，`[T,2048] → [T,2048]`；本地 Q/K `[T,8,128]`、V/Z `[T,16,128]`、g/beta `[T,16]`，相邻两个 V 头共享一个 QK 头。`GdnState.conv` 的逻辑历史为 mixed QKV 最近 3 项 `[4096,3]`（kernel 4；不规定后端环形 buffer 的物理长度）；`recurrent` 为 FP32 `[1,16,Dv,Dk]`，初值零。必须区分 Dv/Dk 轴序，不能因都为 128 就直接 reshape 参考实现。分块 prefill 与单步 decode 都读旧状态、写新状态。`I:24`、`:73`；`cfg:69`，`M:181`、`:461`、`:561`；qwen38 ABI 的轴序见 `tools/qwen38_gdn_tp2_probe.py:39`、`:49`。

## 3. PLE：层内增量与 host 表

- **S** `cfg:90`、`:101`，`M:1529`、`:1547`，`L:192`：一基 `[2]` 只对应 `layers.1`；输入是**尚未做 attention HC mix** 的四路原始 residual。`Ple.forward(streams,step,state) -> Tensor` 返回 `[T,8192]` BF16 **delta**，layer 外围在同一层内加一次，不返回已相加的 streams。`M:912`、`:975`，`I:67`（接口为 **H**）。
- **S/H** `I:62`：`lookup(token_ids,previous_ids,metadata: Qwen4PleHashMetadata,table: LazyPleEmbedding) -> Tensor` 在 CPU 输出 BF16 `[T,2048]`。历史二元组按旧→新，首步填模型 EOS `248044`；为每个 token 构造 `(当前,前一,前二)`，**不跨前一个 EOS**，不足补 EOS。直接用 `qwen4_ngram_row_ids(window,metadata) -> tuple[int,...]`，按 2-gram 的 8 头再 3-gram 的 8 头，把 16 个 `table.lookup_row(id) -> bytes` 各 256 字节按原 BF16 位解释成 `[16,128]`，禁止当成 128 个数值整数再 cast。顺序和重复都保留。`M:830`、`:855`、`:886`，`P:52`、`:193`。由 `forward` 在成功消费当前 chunk 后推进历史，`lookup` 本身不推进。
- **S/H**：模型装配时绑定 `qwen4_ple_hash_metadata(config,2)` 与 `LazyPleEmbedding(checkpoint_dir,num_embeddings)`；用 `inspect_qwen4_ple_inventory` 核全，三组 checkpoint buffer 值必须与 hash metadata 对照，不以推导值掩盖冲突。每进程独立只读 store，可查全局行，不按 TP 拦掉一半行；两 rank 使用同一文件来源。模型退出/初始化异常释放 `close()`；不按 step 关闭，不复制整表。越界、缺 shard、miss、关闭后访问沿用 `P:132`、`:193`、`:213` 的异常。`L:106`、`:169`；metadata 正文限制见 `reports/qwen4-loader-ple-20261204.md:341`。
- **S/H**：rank 侧只接收本次 `[T,2048]` 特征；PLE 小投影及三个 norm 复制。key → `[T,4,2048]`、shared value → `[T,2048]`，以各 stream gate value；增量是 gated value 加其归一化后的膨胀 depthwise conv 输出。kernel=4、dilation=3，需要 `[8192,9]` 归一化 gated value 的历史（初始零），与 GDN conv 是两份不同状态。`I:30`，`M:927`、`:945`、`:977`。mmap 主机页仍可能驻留，不承诺 RSS 或延迟。

## 4. MoE：先定义路由归属，再归并

**D/S**：256 routed，top-8，routed/shared intermediate 均 512。`cfg:78`、`:93`、`:119`，`M:668`、`:707`、`:728`。以下均为 **H** 的逻辑张量接口（`I:99` 至 `I:122`）；除 `ep_rank` 在 CPU，均在**当前 rank 的计算域**。CPU 对照时可把整个 rank 的计算域放 CPU；绝非让 CPU 搬运逐专家中间值。

| 函数签名（类型详见 `I:112`） | 输入 → 输出及不变量 |
|---|---|
| `route(hidden: Tensor) -> Routes` | 两 rank 输入相同 BF16 `[T,2048]`；logits `[T,256]`，FP32 softmax、选 8、按目标配置归一化，再回 BF16 `[T,8]` weights；全局 ID 转 I32 `[T,8]`，逐行 8 个互异、范围 `[0,256)`；两 rank 必须拿到同一组 `(id,weight)`，含并列情形。固定配置类 `C:164` 的 `norm_topk_prob=True`，`M:718`。不返回训练 logits。 |
| `group(hidden: Tensor,routes: Routes,ep_rank: int) -> ExpertGroup` | 只接收 rank `r` 所有的 `[128r,128(r+1))` 分配；按 local ID 分组。`hidden[M,2048]` BF16；`offsets[129]` I32 从 0 到 M、非递减，空 expert 允许；`token[M],slot[M]` I32 指回原 token 和 top-8 列。`M₀+M₁=8T`，每一对恰好一次，不按 capacity 丢弃。 |
| `experts_forward(group: ExpertGroup) -> Tensor` | 本地 BF16 `gate_up_proj[128,1024,2048]` 每 expert 前 512 行 gate、后 512 行 up；`down_proj[128,2048,512]`。SwiGLU 后返回 BF16 `[M,2048]`，仍按 group 行序，**不乘**路由权重，`M=0` 合法。 |
| `shared_forward(hidden: Tensor) -> Tensor` | BF16 `[T,2048] → [T,2048]`，shared down 的 TP 部分和先归并，再乘每 token 的 `sigmoid(shared_expert_gate)`，返回两 rank 相同的 gated shared；不参加 top-8。 |
| `combine(group: ExpertGroup,expert_output: Tensor,routes: Routes,gated_shared: Tensor) -> Tensor` | 依 `(token,slot)` 取权重，仅此处加权、按 token scatter-sum 成 `[T,2048]` FP32 部分和；EP2 sum 后**再**加一次 gated shared，回 BF16 `[T,2048]`。空 rank 仍贡献零并参与归并。FP32 归并是本设计选择，不声称与 `M:700` 的逐次舍入逐位相同。 |

**D/H**：这里利用两 rank 已各有完整 `[T,H]`，不需另一个跨 rank 的 token dispatch/逆置换协议。qwen38 是 512/top-10/640、每 rank 256 experts，使用 G128 非对称 INT4 codes、FP16 scale/offset/weight_sum 和 W4A8 pack；本接口只接 BF16 的三维专家参数，既没有上述字段也不调用量化入口。`results/qwen38/tp2-validation-20261018/README.md:32`、`:34`、`:59`。容量、精度和通信表现不能由分组整除推得。

## 5. QSA：完整 KV 与有尾部的索引

- **D/S**：`cfg:14`、`:21`、`:92`，`M:1292`、`:1399`。每个 full 层独享主 KV 和 indexer，不与别层或 GDN 共用。全局 Q16/KV2/D256，local Q8/KV1/D256；indexer 是独立的 Q4/K1/D128。`q_proj` 同时生成 attention gate，主 K 已 norm + RoPE，V 不旋转；稀疏 attention 后 sigmoid gate，再 o_proj。`M:1439`、`:1485`。
- **H**：`Qsa.append_kv(kv: MainKV,start_pos: int,key: Tensor,value: Tensor) -> None` (`I:36`、`:92`)。输入各 BF16 `[T,1,256]`；主池每层每 rank 两份，目标桥接 FP16（写入时显式转换），逻辑页 `[P,16,1,256]`，同一请求的 I32 `block_table[1,B]` 将逻辑页映到池中合法页。只向位置 `[start_pos,start_pos+T)` 已分配的槽写；容量不足、页缺失/非法、非追加均拒绝。C16 是**提议逻辑页大小**，物理 NZ 轴序、stride、allocator 和算子接受的页大小待对接，不把这个 shape 当作可直接传给内核的 tensor descriptor。主 KV 保留全部已接受 token；budget 不控制页数。`tools/qwen38_qsa_probe.py:12` 展示的是另一已记录探针布局，不照搬。
- **H/S**：`QsaIndexer.select(hidden,rope,step,state: IndexState) -> Selection` (`I:43`、`:77`、`:84`)。入参 BF16 `[T,2048]`、cos/sin；从同一层过去 `S=start_pos` 的状态继续。`compressed_keys` 是全组平均（FP32）、回 BF16、norm、用**组首** RoPE 后的 BF16 K，合法前缀 `[S//4,128]`；`tail[3,256]` BF16 保存至多三个尚未满组的 `[raw_k128,cos64,sin64]`，仅前 `S%4` 项有效。新 token 跨调用凑满 4 才追加一组；调用后两者的有效长度按 `S+T` 更新，不另存冗余计数。目标源码原来以四槽临时张量组织尾部，三槽是 adapter 的持久逻辑，不改压缩语义。`M:1116`、`:1335`、`:1345`。
- **H/S**：对每个 query 独立，最多看 `floor((position+1)/4)` 个完整历史组，FP32 打分（4 query 头的 ReLU 分数求和）；最多选 512 个**组号**，再附加该 query 已可见的连续尾部 0..3 个 token。`Selection` 四张量均 I32、同 rank：`group_indices[T,512]`（行内互异，仅前 `group_counts[t]` 个有效，未用槽 `-1`）、`group_counts[T]`、`tail_starts[T]`（完整组后首 token 的绝对序号）、`tail_counts[T]`。例如总可见长度 2051 时最多 512 组和 3 个尾 token；第 2052 个 token 使其成为完整组，不能照旧保留旧尾或只保留最后 2048 个 KV。`M:1182`、`:1217`、`:1230`、`:1355`。目标参考返回的是**展开的 token 索引**；本接口保留有计数的 group/tail，由已有 ABI 展开，不能把 token IDs 或物理页号传作 group IDs。
- **H**：`Qsa.forward(hidden,rope,step,state: QsaState) -> Tensor` (`I:89`) 负责主 K/V 只写一次，indexer 只推进一次，把 selection、页表与 query 起止（单请求 `[0,T]` I32）送稀疏入口。即使整块主 KV 已写完，每行 selection 仍不能看到未来。返回 `[T,2048]` BF16。`M:1450`、`tools/qwen38_probe.cpp:6`。

## 6. HC、状态与精度

**S/H**：`GatedResidual.mix(streams) -> (mixed, weights)`、`inject(streams,block_output,weights) -> streams`，`FinalMixer.mix(streams) -> hidden`（`I:125`、`:133`）。每层两套 HC 均先以 H=2048 为组做 RMSNorm；down `[256,8192]` → 除 4、SiLU → up `[8192,256]` → sigmoid，按 4 路逐元素加权再取均值得 `[T,H]`；独立 `[4,8192]` 投影给出 `2*sigmoid(proj/4)` 的 `[T,4]` injection weights。`inject` 把 block 输出 `[T,H]` 广播到 4 路乘 weights，加回 **mix 时的原始** streams，不是 norm 后的值。没有跨 step 的 HC state。末尾 mixer 不产生 injection weights。`M:1491`、`:1509`、`:1564`、`:1592`。

| 生命周期与位置 | dtype 与责任 | 证据 |
|---|---|---|
| 模型/进程，跨请求 | checkpoint 文本参数 BF16；PLE hash buffers I64/CPU、mmap 是只读 BF16 bytes；模型拥有表，request 不释放它。普通 RMSNorm 在 FP32 计算且按 `(1 + weight)` 缩放后回输入 dtype；GDN 的 gated norm 用自身权重语义。 | **D/S** `cfg:12`，`L:223`，`P:87`，`M:91`、`:112` |
| 请求×rank，跨 step | CPU `length`、层 1 的两个历史 ID；计算域中 30 组 GDN conv BF16/SSM FP32、10 组主 KV FP16/压缩 K 和尾 BF16、层 1 的 PLE conv BF16。新请求 length=0、有效 KV/组/尾为空、卷积与 recurrent 零初始化，ID 历史 EOS。页池由运行时持有，请求只借用分配页。40 层用同一旧 length；成功完成后递增一次，不在每层递增，失败后的部分更新状态直接作废，不续跑。结束时归还页、丢弃历史，禁止跨请求串态。 | **H** `I:24`、`:30`、`:36`、`:43`、`:55`；**D** `cfg:75` |
| 本次调用，rank 计算域 | embedding、streams、mix/inject、MoE 隐层与返回值 BF16；router softmax/top-8 归一化、routed 归并、QSA 打分/分组均值、GDN 衰减与 recurrent 累加 FP32。HC 混合/注入持有的 residual、weights、低秩临时量，MoE 分组/选择置换、QSA selection、RoPE 和 PLE 查到的行都不跨 step。 | **S** `M:561`、`:716`、`:1343`、`:1509`；**H** `I:61`、`:77`、`:99`、`:125` |
| 仅在算子调用边界 | 设计的 GDN 桥：Q/K/V/beta 显式 BF16→FP16，g、SSM 始终 FP32；QSA 桥：Q 和主 KV 显式 FP16、索引保持 I32，attention 输出回 BF16 再走模型路径。不得把整个模型、indexer 或 recurrent state 随算子统一 `.half()`。FP32/FP16 对照、舍入、溢出都未验证；不支持则拒绝绑定，不自动换实现。 | **H**；qwen38 调用证据 **S** `tools/qwen38_gdn_tp2_probe.py:34`、`:55`，`tools/qwen38_qsa_probe.py:12`、`:20` |

## 7. qwen38 复用边界

| 复用矩阵分类 | 本设计的处理 |
|---|---|
| 直接沿用 | **S/D**：保留既有 GDN `chunk_gated_delta_rule_310`（含 initial/final state、cu_seqlens）与 `npu_recurrent_gated_delta_rule_310` 入口及 causal-mask 修正；沿用 QSA sparse 底层的 group/count/tail/page-table 调用形状，不另定义第二套内核签名。探针 namespace 不是生产 API。单请求 compact state 预算判定属于 worker，不在 adapter 重写。`tools/qwen38_gdn_tp2_probe.py:57`、`:65`，`tools/qwen38_probe.cpp:6`，`patches/qwen38/gdn-causal-mask-vector.patch:1`，`patches/qwen38/compact-single-request-budget.patch:1`。**H**：沿用以后的绑定仍以目标 ABI 校验为前提。 |
| 改接口后复用 | **D/H**：GDN 改 head map/state；QSA 改本地 8Q、indexer、页表和组选择；HC 保留 mix/inject 语义，重绑 rank-256 权重；MoE 沿用 EP 分专家思路，不沿用 W4 loader。PLE 复用的是 qwen38 的 file-backed 生命周期；目标可直接调用的是 `2034969` 的 `L:106`、`:184` 和 `P:52`、`:193`，不是 qwen38 的 hash/offset。`reports/qwen4-310p-reuse-matrix-20261204.md:40` 至 `:45`。 |
| 目标专属 | **H**：本文 `I:137`、`:144` 的模型、层、状态 wiring，以及本表列出的非 PLE 参数绑定是 Qwen4 工作；不重写已有 PLE mapper。量化转换不在首版。`reports/qwen4-310p-reuse-matrix-20261204.md:51`。 |
| 等待上游/不纳入首版 | **D/H**：不注册到生产 vLLM，不复制 qwen4_exp wrapper，不涉及 MTP/vision/graph、长上下文容量或调度规格。`reports/qwen4-310p-reuse-matrix-20261204.md:56`。 |

## 8. CPU 核验与停点

- **S/D**：`git log -1 --format=%h -- runtime/vllm_ascend/_310p/models/qwen4` → `2034969`。只读本地 `cfg`、`idx`、33 份汇总 header JSON 和上述源码；未打开 checkpoint 正文。用 `jq` 检查代表层各叶 shape/dtype；一次性标准库 Python 集合比对将 §1 的展开集合与 index 对齐，并核对每个名字所在文件与 header 相同。结果：1466/1466，30 linear+10 full；1102 文本键加 364 个明确排除项，无其他键。`inspect_qwen4_ple_inventory` 无缺失/多余；逐个调用旧 mapper，128 个 shard 行区间从零连续。**没有**逐层加载或执行参数切片。
- **S**：`PYTHONPYCACHEPREFIX=/tmp/qwen4-adapter-pyc python3 -m py_compile runtime/vllm_ascend/_310p/models/qwen4/adapter_interface.py` 退出 0。`PYTHONPATH=runtime python3 -S` 导入骨架并用 `inspect.signature` 读取 model/layer/PLE/QSA/MoE 入口，通过；`torch`、`torch_npu`、`vllm` 均未导入。`python3 -m unittest discover -s tests -p 'test_qwen4_loader_ple.py' -v`：8/8 通过，使用合成 fixture；仅证明已有 CPU loader/PLE 合同，不验证新模型数学。
- **H，未决**：全模型 binding/TP 切片及每 rank 顺序、MoE 并列路由一致性和 FP32 归并误差、PLE 三个 buffer 的实际数值、QSA 每 token 展开集合与参考的一致性（尤其跨块尾组）、主 KV 物理布局和 FP16 桥接、GDN recurrent 轴序与精度，都需要后续独立门禁。首轮 CPU 对照宜比较单块和分块（QSA 在 3→4、2048→2051→2052，PLE 含 EOS），再比较双 rank 重组结果；本次没有运行这些数值测试。
- **S，交付边界**：只新增本文和 `I`，骨架没有算子、forward 实现、模型注册、默认交付或部署变更。不占 NPU，不跑容器，不下载权重，不做量化，不提交 Git。没有端到端、设备精度、性能、显存或上下文长度结论。
- **S，计划外发现并停下**：起始 `git status --short --untracked-files=all` 为空；收尾时除上述两份交付物，另有 `M tests/test_qwen4_loader_ple.py` 和 `?? runtime/vllm_ascend/_310p/models/qwen4/ple_memory_bench.py`，均非本次写入。未回退或纳入设计；8/8 是运行时工作树的测试结果，不是对干净提交 `2034969` 或新增 benchmark 的独立验收。

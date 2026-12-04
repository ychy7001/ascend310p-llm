# Qwen4 Loader Contract / PLE Lazy mmap

日期：2026-12-04（Asia/Shanghai）
目标仓库：`/home/ychy/workspace/ascend310p-llm`
模型：`Qwen/Qwen4-35B-A3B`
revision：`c06f0c19d9411aba77f8d5948f69ae825c7161cb`

## 结论摘要

- **namespace 判定：** `config.text_config.ple_layer_ids=[2]` 是一基 decoder layer ID。固定 Transformers `v5.26.0` 的 `Qwen4MoeTextDecoderLayer.__init__` 用 `layer_idx + 1` 与该列表比较，因此配置层 2 对应零基 checkpoint namespace `model.language_model.layers.1.ple`。这是 **source-code verified**，不是按名称猜测。
- **完整 header 清单：** index 的 1466 个 tensor name 分布在 33 个 safetensors 文件；对 33 个文件只读取 8-byte header length 和 JSON header 后，得到 1466/1466 名称，逐文件与 index 完全一致。**documentation verified + experimentally verified**。
- **PLE 清单：** 137 个必需 PLE tensor 全部在 index 中找到，缺失 0，多余 PLE 名称 0。128 个 ngram shard 每个 `[1250028,128]` BF16；9 个 projection/norm/metadata tensor 的 dtype/shape 见下文。**experimentally verified（index + header）**。
- **实际正文覆盖：** 只完整下载了 `model-00001-of-00033.safetensors` 一个文件；LFS SHA-256 校验通过。该文件含真实 PLE shard `0..11`，不含 shard 64/127、projection、conv、norm 或 I64 metadata 的正文。没有下载其他 safetensors 正文。
- **lazy mmap：** 新增的 CPU-only `LazyPleEmbedding` 首次访问某 shard 时才打开其文件、读 header、建立只读 mmap；行访问返回复制出的 BF16 bytes；无效 ID、未命中文件和关闭后访问都会抛异常，不静默补零。**source-code verified + CPU test experimentally verified**。
- **RSS：** 建立 12 个真实 shard 的 mmap 后 RSS 只增加约 1.1 MiB；但对这 12 个 shard 做宽域随机访问后，内核页缓存使映射 VMA RSS 增至约 3.0 GiB（10 万次）和 3.58 GiB（100 万次）。因此本次实测证明“初始化不整表驻留”，但**没有证明 RSS 与访问次数完全脱钩**；随机访问覆盖了几乎整个已下载 3.84 GB 文件，这是必须保留的限制。
- **全量地址空间：** 以完整 PLE header 计算的 41,002,975,512 bytes（38.186997 GiB）做临时稀疏文件 mmap，`VmSize` 增加 41,002,979,328 bytes（页对齐差 3,816 bytes），`VmRSS` 不变。该探针只测地址空间，不读取伪文件，也不是模型权重。
- **范围：** 未碰 NPU、容器、量化、GDN 或 `_310p/attention/`、`_310p/ops/fla/`；未提交 git；未修改 upstream。

## 1. 修改文件

| 文件 | 内容 |
|---|---|
| `runtime/vllm_ascend/_310p/models/qwen4/loader_contract.py` | Qwen4 PLE namespace → 模块路径/参数名映射；完整 PLE expected/found/missing/unexpected 清单；一基层号判定；ngram hash layout 和 shard 行区间。 |
| `runtime/vllm_ascend/_310p/models/qwen4/ple_mmap.py` | Safetensors header reader、BF16 file-backed lazy mmap、按全局行号分片、显式 miss/out-of-range 错误、`close()` 和 context-manager 异常释放。 |
| `tools/qwen4_loader_ple_audit.py` | 纯 CPU 真实文件校验：LFS SHA、index/header 一致性、48 行逐元素比较、1000 个 hash ngram 样本、RSS/VMA `Rss`/`VmSize` 记录。 |
| `tests/test_qwen4_loader_ple.py` | 7 个标准库 `unittest` CPU 用例，覆盖 layer mapping、完整/缺失/多余清单、hash geometry、mmap 延迟打开、缺失 shard、边界错误、异常释放。 |
| `reports/qwen4-loader-ple-20261204.md` | 本报告。 |

没有把权重文件、运行日志或 fixture 写入任一业务仓库；完整模型文件位于 `/tmp/qwen4-loader-ple-20261204.3gjR5Z5m/`。

## 2. Namespace → module tree

### 2.1 判定证据

固定源码通过代理读取：

- `transformers/v5.26.0/src/transformers/models/qwen4_moe/configuration_qwen4_moe.py:46-47`：`ple_layer_ids` 文档明确为 **one-indexed decoder layer ids**。
- `.../modeling_qwen4_moe.py:1522-1532`：`Qwen4MoeTextDecoderLayer` 使用零基 `layer_idx` 构造层，并执行 `config.ple_layer_ids.index(layer_idx + 1)`；当 `layer_idx=1`、配置为 `[2]` 时，得到 PLE module。
- `.../modeling_qwen4_moe.py:796-828`：`Qwen4MoeTextNGramEmbedding` 以 `ple_layer_index` 生成 hash head layout，并创建单一 padded embedding；checkpoint 的 128 shard 是其保存布局。
- 目标 revision 的真实 index/header：所有 PLE names 均为 `model.language_model.layers.1.ple...`，没有 `layers.2.ple...`。

**判定：** `ple_layer_ids=[2]` → config 一基层 2 → model/checkpoint 零基层 `layers.1`。两种可能性中，`layers.2` 与固定 Transformers 构造语义不符，已用单测断言拒绝。

证据等级：**source-code verified + header experimentally verified**。

### 2.2 目标模块和参数名

所有 PLE source name 都先要求匹配：

```text
model.language_model.layers.{zero_based_layer}.ple.{suffix}
```

映射结果 `Qwen4PleTensorTarget` 包含：`source_name`、`target_module_path`、`parameter_name`、`kind`，对 ngram shard 另带 `shard_index`、`row_start`、`row_stop`。

固定必需的 9 个非 shard tensor：

| checkpoint name suffix | target module path | parameter/buffer | header dtype/shape | 完整 header 位置 |
|---|---|---|---|---|
| `key_proj.weight` | `...layers.1.ple.key_proj` | `weight` parameter | BF16 `[8192,2048]` | `model-00032-of-00033.safetensors` |
| `value_proj.weight` | `...layers.1.ple.value_proj` | `weight` parameter | BF16 `[2048,2048]` | `model-00032-of-00033.safetensors` |
| `conv1d.weight` | `...layers.1.ple.conv1d` | `weight` parameter | BF16 `[8192,1,4]` | `model-00033-of-00033.safetensors` |
| `norm_key.weight` | `...layers.1.ple.norm_key` | `weight` parameter | BF16 `[8192]` | `model-00033-of-00033.safetensors` |
| `norm_query.weight` | `...layers.1.ple.norm_query` | `weight` parameter | BF16 `[8192]` | `model-00032-of-00033.safetensors` |
| `norm_conv.weight` | `...layers.1.ple.norm_conv` | `weight` parameter | BF16 `[8192]` | `model-00033-of-00033.safetensors` |
| `ple_embedding.layer_multipliers` | `...layers.1.ple.ple_embedding` | `layer_multipliers` buffer | I64 `[3]` | `model-00033-of-00033.safetensors` |
| `ple_embedding.ngram_heads_vocab_sizes` | `...layers.1.ple.ple_embedding` | `ngram_heads_vocab_sizes` buffer | I64 `[16]` | `model-00033-of-00033.safetensors` |
| `ple_embedding.ngram_heads_offsets` | `...layers.1.ple.ple_embedding` | `ngram_heads_offsets` buffer | I64 `[16]` | `model-00033-of-00033.safetensors` |

128 个 shard 的 source name 统一为：

```text
model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_N.weight
```

其中 `N=0,1,...,127` 每一个均为 **FOUND**；映射到：

```text
target_module_path = model.language_model.layers.1.ple.ple_embedding.ngram_embedding
parameter_name     = weight
```

### 2.3 Found / missing / extra

| 集合 | 数量 | 清单/结论 |
|---|---:|---|
| 必需 PLE tensor | 137 | 9 个上表 tensor + `shard_0` 至 `shard_127`，每个名称均 FOUND。 |
| 缺失 PLE tensor | 0 | 空集合。 |
| 多余 PLE tensor | 0 | PLE namespace 中没有未识别名称；未知 suffix 会被 `map_qwen4_ple_tensor()` 拒绝。 |
| checkpoint 中不属于本 PLE contract 的 tensor | 1329 | 单独保留在 checkpoint index，不送入 PLE mapper，不静默吞掉；分类见下表。 |

非 PLE tensor 分类（这些不是 PLE 必需项，但 loader contract 明确把它们列为 out-of-scope，而不是当作 PLE 参数）：

| 类别 | 数量 |
|---|---:|
| language attention / GDN / QSA | 369 |
| language MLP / MoE | 287 |
| vision | 333 |
| norm 或其他带 norm 名称 | 85 |
| embedding | 3 |
| lm_head | 1 |
| other | 251 |
| 合计 | 1329 |

### 2.4 完整 header 清单

操作只读 `model.safetensors.index.json`，再对 index 中 33 个文件分别做两个 HTTP Range：

1. `bytes=0-7`：safetensors header length；
2. `bytes=8-(7+header_length)`：JSON header。

每个响应都检查 `206`、`Content-Range` 和精确字节数；没有读取其他文件正文。结果：

```text
files                         33
index tensor names            1466
header tensor names           1466
per-file index/header diff    0
PLE names                     137
```

PLE shard 文件分布：`model-00001` 至 `model-00010` 每个 12 个 shard，`model-00011` 8 个 shard；9 个非 shard PLE tensor 位于 `model-00032`（key/value/norm_query）和 `model-00033`（conv、两个 norm、三个 I64 metadata）。

**这解释了单文件覆盖边界：**完整下载的 `model-00001-of-00033.safetensors` 只含 `shard_0..11`；header-only 定位显示 `shard_64` 在 `model-00006`、`shard_127` 在 `model-00011`，但它们的正文没有下载。

证据等级：**header experimentally verified**。

## 3. PLE host / lazy mmap 契约

### 3.1 几何和索引

目标 config 的 `text_config`：

```text
ngram_size                  3
ngram_vocab_size_base       10,000,000
heads_per_ngram             8
make_ngram_vocab_size_divisible_by 512
split_ngram_parts           128
ple_embed_dim               2048
```

两个 ngram order（2-gram、3-gram）各 8 个 hash head，共 16 个 head。每个 head 的 vocab size 是从 base 10,000,000 之后按固定 prime 序列取值，row ID 是：

```text
mixed = token[0] * multiplier[0]
for position in 1..ngram_order-1:
    mixed = int64_bitwise_xor(mixed, token[position] * multiplier[position])
head_row = nonnegative_remainder(mixed, head_vocab_size[head]) + head_offset[head]
```

最终 16 个 `head_row` 拼接为当前 token 的 PLE row-ID 列表。`qwen4_ngram_row_ids()` 明确要求调用方传入按模型语义排列的 `(current, previous, older)` token window；不会擅自补零。模型 forward 的 EOS/context padding 由上游 token-history 逻辑负责。

从 config/source 派生得到：

```text
total padded embedding rows 160,003,584
rows per checkpoint shard     1,250,028
raw embedding bytes           40,960,917,504 (38.147827 GiB)
full PLE bytes incl. 9 extras 41,002,975,512 (38.186997 GiB)
```

连续 shard 规则：

```text
shard = global_row_id // 1,250,028
row   = global_row_id %  1,250,028
file_offset = safetensors_data_base
            + tensor.data_offsets[0]
            + row * 128 * 2
```

因为本模型总行数正好可被 128 整除，所有 shard 都是 `[1250028,128]`；实现仍按 `ceil(num_embeddings / split_ngram_parts)` 和最后 shard 的 `min()` 计算，不凭固定常数静默截断。

### 3.2 mmap 建立、读取和释放

`LazyPleEmbedding` 的生命周期：

1. 构造时只保存 checkpoint directory、index path、geometry 和空的 `_mapped` 字典；不申请 dense host table，也不打开全部文件。
2. 首次 `lookup_row(row_id)` 时通过 index 找到对应 tensor 文件，读取该文件 header，检查 dtype=BF16、shape、data byte 数；按系统 mmap allocation granularity 对 data offset 向下对齐，然后建立 `ACCESS_READ` mmap。
3. 同一 shard 的后续读取复用该 mapping；行切片立即转换为 `bytes` 返回，调用方不会持有 mmap view。
4. `close()` 先关闭 mmap，再关闭文件句柄，清空缓存；`__enter__/__exit__` 覆盖正常和异常路径。
5. 建立 mapping 的任何异常会关闭已经打开的文件和部分 mapping 后重新抛出原异常。

越界和未命中行为：

| 输入情况 | 行为 |
|---|---|
| `row_id is None` | `PleNgramMissError`；表示调用方没有可用 ngram row ID。 |
| 非整数 row ID | `TypeError`。 |
| `row_id < 0` 或 `row_id >= num_embeddings` | `IndexError`。 |
| row ID 合法，但 index 中的 shard 文件不存在 | `PleShardUnavailableError`。 |
| header 缺 tensor、dtype/shape/byte size 不符 | `PleShardUnavailableError` 或 `ValueError`。 |
| `close()` 后再次访问 | `RuntimeError`。 |

任何异常路径都不返回零行；没有 fallback、静默截断或兼容别名。

### 3.3 和 dense `HostUvaBuffer` 的接口差异

参考实现的 dense host/UVA 路径在构造阶段分配完整 host tensor，并把它作为 device/UVA lookup 的 backing storage；其容量按整张 PLE 表计入。Qwen4 的 38.19 GiB full PLE 超过约 31 GiB host RAM，因此本实现采用 qwen38 已验证的 file-backed lazy shard 方案：

| 维度 | dense HostUvaBuffer 风格 | 本实现 |
|---|---|---|
| 存储 | 一次分配完整 host/UVA tensor | checkpoint 文件 + 每 shard 独立 read-only mmap |
| 建立时机 | 初始化即分配整表 | 首次访问具体 shard 才 mmap |
| lookup 返回 | 通常是 device/UVA 可消费 tensor | CPU `bytes` 行；上游负责后续转换/传输 |
| 内存核算 | dense allocation 约等于完整表 | 初始只保留 index/句柄；访问页进入 OS page cache/RSS |
| 生命周期 | buffer/device backing 生命周期 | 显式 `close()`，context manager 异常释放 |
| 缺失行为 | 依赖 device path 约束 | 明确抛 `PleShardUnavailableError`，不补零 |

qwen38 方案依据：`AscendPLELazyShardEmbeddingMethod` 的源码路径和符号在 `/home/ychy/llmbench/vllm-src/qwen38_ngram_embedding.py` 临时抓取副本中，核心区间为 `:499-513`、`:580-624`、`:632-680`；本仓库 qwen38 文档还明确说明 lazy mmap 不等于 page-cache 为零。Qwen4 本实现不复用 NPU/UVA 代码，而是复用它的“按 128 shard、按需 mmap、close 清理”生命周期语义。

证据等级：**source-code verified（qwen38/reference）+ CPU implementation verified**；HostUva 对照不是 Qwen4 NPU 实测。

## 4. 真实下载和完整性门禁

### 4.1 只下载一个完整文件

HF API 返回：

```text
file  model-00001-of-00033.safetensors
size  3,840,087,952 bytes
lfs.oid 8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980
```

下载目录：`/tmp/qwen4-loader-ple-20261204.3gjR5Z5m/`，不在 `ascend-lab/reference`、`ascend310p-llm/reference` 或其他业务目录。

命令路径：

```bash
curl --proxy http://127.0.0.1:1081 --continue-at - ... \
  https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c06f0c19d9411aba77f8d5948f69ae825c7161cb/model-00001-of-00033.safetensors
aria2c --continue=true --split=8 --max-connection-per-server=8 \
  --all-proxy=http://127.0.0.1:1081 ...同一个 URL...
sha256sum model-00001-of-00033.safetensors
```

curl 先留下约 134 MiB 部分文件，随后 aria2c 以同一 URL、同一 proxy、接续模式完成单文件；没有请求其他权重正文。最终：

```text
local size  3840087952
local sha256 8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980
HF lfs.oid  8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980
```

证据等级：**experimentally verified**。哈希通过后才进行了正文抽样。

### 4.2 其他文件只读 header

为满足完整 namespace 清单，另对 index 中其余文件只请求 safetensors header Range；每个响应严格校验 `206 Content-Range` 和字节数。没有把这些文件写成完整权重文件，也没有读取其 tensor data offsets 正文。

这不是额外 shard 下载：唯一完整 safetensors 文件仍然只有 `model-00001-of-00033.safetensors`。

## 5. 真实抽样结果

审计命令：

```bash
python3 tools/qwen4_loader_ple_audit.py \
  --config /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/config.json \
  --index /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/index.json \
  --weights /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/model-00001-of-00033.safetensors \
  --expected-sha256 8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980 \
  --full-ple-bytes 41002975512
```

结果：

| 项目 | 结果 | 证据等级 |
|---|---:|---|
| index PLE required/found/missing/unexpected | `137 / 137 / 0 / 0` | experimentally verified |
| 完整 header index/name 对照 | `1466 / 1466`，差异 0 | experimentally verified |
| 真实 payload PLE shard 覆盖 | `shard_0..11`，12/128 | experimentally verified |
| mmap vs 直接 `os.pread` 行比较 | 48 行，128 个 BF16 元素逐元素 bitwise 相等 | experimentally verified |
| 随机 ngram 窗口 | 1000 个 | experimentally verified（hash/path） |
| 其中落入已下载 shard 并与真实正文比较 | 89 | experimentally verified |
| 其中落入未下载 shard 并触发 unavailable | 911 | experimentally verified |
| shard_64 / shard_127 payload | 未下载；只完成 header 定位 | 未覆盖 |
| key/value/conv/norm/metadata payload | 未下载；只完成 header 定位 | 未覆盖 |

`shard_0..11` 每 shard 取 4 行：首行、中间行、末行、固定随机行。直接路径从完整 safetensors 文件按 `data_base + data_offsets[0] + row*128*2` 用 `os.pread` 读取；mmap 路径按相同 global row ID 读取；比较的是 128 个 BF16 storage words，不是近似浮点比较。

### 5.1 RSS / page cache / VmSize

以下是最终审计进程的 `/proc/self/status` 和对应 safetensors VMA `/proc/self/smaps` 结果。`mapped_file.Rss` 是该文件映射的 resident pages；`system_cached` 是全机 `/proc/meminfo` 的 `Cached`，会受其他进程影响，因此只作辅助值。

| 阶段 | VmSize | VmRSS | 该文件 VMA Size | 该文件 VMA Rss | system Cached |
|---|---:|---:|---:|---:|---:|
| before mmap | 31.64 MiB | 20.08 MiB | 0 | 0 | 41.17 GiB |
| after mmap（12 shard） | 3.61 GiB | 21.17 MiB | 3.58 GiB | 2.68 MiB | 41.17 GiB |
| 100,000 次随机 row lookup | 3.61 GiB | 2.95 GiB | 3.58 GiB | 2.93 GiB | 41.17 GiB |
| 1,000,000 次随机 row lookup | 3.61 GiB | 3.60 GiB | 3.58 GiB | 3.58 GiB | 41.17 GiB |

实际观察：

- 建立 mmap 的地址空间约 3.58 GiB，但初始 RSS 只约 21 MiB；没有 dense 38.19 GiB host allocation。
- 由于测试随机范围覆盖已下载的 12 个 shard，10 万/100 万访问触及了几乎整个 3.84 GB 文件，RSS 随 OS page cache 进入而增长。这个现象是 file-backed lazy mmap 的正常页驻留行为，不应解释为 Python dense copy。
- **原任务“RSS 增长与访问量脱钩”在本机这组宽域随机访问上未达成。** 能确认的是“映射建立与物理驻留脱钩”；不能承诺任意随机访问模式都保持低 RSS。

完整 PLE VmSize 探针：

```text
full PLE bytes from all headers  41,002,975,512 (38.186997 GiB)
sparse mmap VmSize delta         41,002,979,328 bytes (38.187000 GiB)
page-alignment delta              3,816 bytes
VmRSS before/after               20.63 MiB / 20.63 MiB
```

该 probe 只在临时目录创建 sparse file 并建立地址空间映射，未读取 hole，不能当成真实完整 PLE payload 实验。

## 6. 测试命令和输出

```bash
python3 -m unittest discover -s tests -p 'test_qwen4_loader_ple.py' -v
```

输出摘要：

```text
Ran 7 tests in 0.903s
OK
```

另外通过：

```bash
python3 -m py_compile \
  runtime/vllm_ascend/_310p/models/qwen4/loader_contract.py \
  runtime/vllm_ascend/_310p/models/qwen4/ple_mmap.py \
  tools/qwen4_loader_ple_audit.py \
  tests/test_qwen4_loader_ple.py
```

没有运行 pytest（本机 CPU Python 环境未依赖它），标准库 unittest 已覆盖新增实现。

## 7. 真实限制 / 未决项

1. **未做 NPU 或完整 vLLM model registration。** 本轮实现的是 CPU loader/PLE contract 和真实文件审计，不是 Qwen4 端到端 wrapper、TP2/EP2、HCCL 或 310P serving 集成；没有硬件结果。
2. **只一个完整 safetensors 文件。** shard_64、shard_127、9 个 non-shard PLE tensor 只读了 header，没有 payload 行比对；没有违反“总下载量只有一个完整文件”的边界。
3. **metadata 数值未从 checkpoint payload 读取。** 1000 个 ngram row ID 使用 pinned Transformers 源码和公开 config 推导；shape/dtype/namespace 来自完整 header。要验证 checkpoint 中 3 个 I64 tensor 的具体值，必须再取其所在文件正文，这一轮没有做。
4. **RSS 不是全量 128-shard 真实冷读。** 真实 RSS 曲线只覆盖已下载的 12 个 shard；完整表 VmSize 是稀疏地址空间 probe。冷磁盘、多进程、多 rank page-cache 行为仍未验证。
5. **非 PLE tensor 被分类但未加载。** 1329 个 language/vision/MLP/attention tensor 由 index/header 清单显式保留并分类；本任务没有为它们实现 Qwen4 全模型参数加载或 TP 切分。
6. **未改 upstream / 未提交 git。** 现有 dirty worktree 中与本任务无关的用户变更未触碰；本仓库新增文件保持未提交状态。

## 8. 证据索引

| 结论 | 证据等级 | 位置 |
|---|---|---|
| `Qwen4MoeForConditionalGeneration` / `qwen4_moe` / `ple_layer_ids=[2]` | documentation verified + header experimentally verified | 临时下载的 `config.json`；用户指定 reuse matrix |
| `[2]` → `layers.1` | source-code verified | Transformers `v5.26.0` `configuration_qwen4_moe.py:46-47`、`modeling_qwen4_moe.py:1522-1532` |
| shard contiguous row split | source-code verified + header experimentally verified | qwen4_exp reference `amd/ple_layer.py:443-455`；目标 128 headers 的形状/offset |
| file-backed lazy mmap lifecycle | source-code verified | qwen38 `AscendPLELazyShardEmbeddingMethod` `:499-680`；本实现单测 |
| target file integrity | experimentally verified | HF API `lfs.oid` vs full-file SHA-256 |
| 33 headers / 1466 names | experimentally verified | index + 33 header-only Range responses |
| 48 real rows equal | experimentally verified | `qwen4_loader_ple_audit.py` final output |
| 1000 ngram hit/miss paths | experimentally verified（选中 shard 范围内） | final audit output |
| 38.187 GiB VmSize | experimentally verified（sparse address-space probe） | final audit output；不是完整权重读取 |
| NPU / end-to-end Qwen4 | 未验证 | 本轮明确不执行 |

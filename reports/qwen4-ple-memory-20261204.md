# Qwen4 PLE CPU 内存策略预研

日期：2026-12-04（Asia/Shanghai）  
范围：CPU-only；真实 safetensors `model-00001-of-00033.safetensors` 内 PLE shard 0..11。没有下载权重、调用 NPU、运行容器或提交 git。

## 结论摘要

- **[E1 实测]** 256 MiB 策略预算、独立进程触碰 4 GiB 匿名页、每类 100,000 次查询时，普通 mmap 均匀随机查询 RSS 采样峰值约 2.74 GiB、读入约 3.28 GiB；分段 `MADV_DONTNEED` RSS 约 37 MiB，但读入仍约 3.28 GiB。它限制映射进程驻留，不会自动减少底层文件读取。
- **[E1 实测]** `MADV_RANDOM` 与有界 pread 行缓存均匀随机时，读入约 393 MiB 和 398 MiB，较普通 mmap 少约 8.4x/8.2x；代价是约 100,589/0 major faults，p50 约 122/122 us。MADV_RANDOM RSS 约 424 MiB，仍高于 256 MiB 策略预算；pread cache 的数据容量约 24.3 MiB，进程 RSS 约 71.3 MiB。
- **[E1 实测]** 本次文本字节近似只有 4,122 个不同的可用 row ID。它重复访问时，pread 缓存和 MADV_RANDOM 的 p95 约 1.9/2.9 us、p99 约 122/129 us，RSS 约 31.9/48.2 MiB；普通 mmap 和 DONTNEED 的 p99 约 494/484 us。该模式不能替代真实 tokenizer 工作负载。
- **[E2 配置/文件证据]** 文件 SHA-256 为 `8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980`，大小 3,840,087,952 bytes，只含 shard 0..11。未覆盖其余 116 个 shard，结论不能外推成全量 PLE 验收。
- **[E3 推断]** 在真实 tokenizer row 序列可复现前，pread 有界缓存是驻留上限最明确的候选；`MADV_DONTNEED` 是保留 mmap 接口时限制映射 RSS 的办法。当前结果不支持直接把任一策略定为生产默认。

## 阶段性决策（2026-12-04）

- 本阶段保留**普通 mmap**与 **`MADV_RANDOM`**两种候选，不引入有界 pread 缓存作为生产路径。
- **不依据本报告的 UTF-8 字节近似实验决定生产策略**。主口径只是弱近似，`MADV_RANDOM` 的低读入量同时依赖重复行命中与页缓存状态，样本不足以支撑默认值。
- 后续用官方 Qwen4 tokenizer、真实 N-gram 索引和中英代码语料复测，并区分冷/热缓存、RSS/PSS、系统页缓存与实际磁盘读取，再选型。

## 方法

新增 `runtime/vllm_ascend/_310p/models/qwen4/ple_memory_bench.py`，不改 `ple_mmap.py` 行为。四策略使用同一批 safetensors row 地址：

1. `mmap`：只读文件映射，按需缺页。
2. `madv_random`：普通映射后对 VMA 调用 `MADV_RANDOM`。
3. `madv_dontneed`：4 MiB 文件段按 LRU 跟踪，256 MiB 段预算溢出时对最久未用段调用 `MADV_DONTNEED`。这是进程映射驻留预算，不保证页缓存会立即从系统全局回收。
4. `pread_cache`：`os.pread` 单行，Python LRU 最多 `budget_bytes / 256` 行；256 MiB 预算对应最多 1,048,576 行。`pread` 仍使用 Linux 文件页缓存，本策略不声称绕过内核页缓存。

访问分布：

- **主口径（弱近似）**：仓库 `README.md` 和既有 Qwen4 loader 技术报告，共 27,385 字节。没有本机 Qwen4 tokenizer；将 UTF-8 字节值直接当 token ID，使用仓库 `qwen4_ngram_row_ids()` 生成 hash row。共生成 438,128 个 hash row，其中只有落在已下载 shard 0..11 的 41,697 个 row 可访问；这 41,697 个序列循环到 100,000 次，包含 4,122 个不同 row。它是技术文档字节流近似，不是 Qwen4 tokenizer 输出，也不是实际用户 prompt 分布。
- **次口径（压力测试）**：固定 seed `20261204`，均匀随机覆盖 shard 0..11 的全部连续行范围，100,000 次，不作为主要结论。

内存压力：独立 Python 子进程建立匿名 mmap，每隔 4 KiB 写一个字节并保持映射；父进程启动策略查询前后记录系统 `MemAvailable` 和压力子进程 RSS。本次触碰 4,294,967,296 bytes，子进程 RSS 4,315,389,952 bytes；系统可用内存从 57,290,829,824 降至 52,997,369,856 bytes，下降约 4.00 GiB。它是系统级匿名内存压力，不是 cgroup 限制或 OOM 边界；机器仍有较大余量。

指标：minor/major fault 来自 `getrusage(RUSAGE_SELF)` 测试进程差值；读入量来自 Linux `/proc/self/io` 的 `read_bytes`，是内核按进程记账的存储层读取量，不等同设备 NAND 计数；查询延迟用 `perf_counter_ns` 对单次行读取计时，输出微秒 p50/p95/p99；RSS 峰值每 256 次查询采样 `/proc/self/status`，因此是采样峰值，不保证捕获瞬时最大值。每策略前调用 `POSIX_FADV_DONTNEED`，属于 best-effort，不保证设备/控制器缓存冷态。四个策略依次运行，不能排除共享页缓存和其他系统负载对 I/O/fault 的影响。

## 四策略对比

表中 RSS 为进程 RSS 采样峰值；I/O 用 MiB（1024² bytes）；延迟为 us。故障数和字节数是实测原始值。

| 分布 | 策略 | minor / major faults | `read_bytes` MiB | p50 / p95 / p99 us | RSS 峰值 MiB |
|---|---|---:|---:|---:|---:|
| 文本字节近似 | mmap | 1,139 / 3,844 | 472.5 | 0.498 / 2.766 / 494.034 | 268.8 |
| 文本字节近似 | MADV_RANDOM | 254 / 4,385 | 17.1 | 0.472 / 2.855 / 129.442 | 48.2 |
| 文本字节近似 | 分段 MADV_DONTNEED | 79,675 / 3,844 | 472.5 | 5.472 / 28.935 / 484.427 | 36.8 |
| 文本字节近似 | pread + 有界行缓存 | 0 / 0 | 17.1 | 0.328 / 1.899 / 122.287 | 31.9 |
| 均匀随机 | mmap | 19,387 / 32,895 | 3,357.4 | 4.150 / 471.225 / 516.743 | 2,804.8 |
| 均匀随机 | MADV_RANDOM | 0 / 100,589 | 393.0 | 122.125 / 189.574 / 257.238 | 424.4 |
| 均匀随机 | 分段 MADV_DONTNEED | 67,590 / 32,895 | 3,357.4 | 26.636 / 487.566 / 529.126 | 37.0 |
| 均匀随机 | pread + 有界行缓存 | 10,060 / 0 | 397.5 | 121.657 / 153.917 / 203.072 | 71.3 |

pread 行缓存峰值：文本近似 4,122 行（约 1.0 MiB），均匀随机 99,668 行（约 24.3 MiB），均未达到 256 MiB 上限。

## 结果解读

- **普通 mmap [E1]**：访问集中在少量重复行时延迟低，但 mmap 不限制 resident set；均匀随机把映射文件 RSS 推到约 2.74 GiB，并触发约 3.28 GiB 进程读 I/O。文件页可回收，所以这个 RSS 数字不是不可回收匿名内存，但本次压力下内核仍让映射驻留显著增长。
- **MADV_RANDOM [E1]**：均匀随机场景避免大范围预读，读入约 393 MiB，RSS 约 424 MiB；几乎每次查询都伴随 major fault，p50 比普通 mmap 高约 29x。对本次重复文本序列读 I/O 最低一档，低 p99 依赖重复命中及页缓存状态。
- **分段 MADV_DONTNEED [E1]**：四策略中 RSS 最低且低于 256 MiB 预算，说明显式丢弃映射页能约束进程驻留；但它造成大量 minor faults，读 I/O 与普通 mmap 相同，p95/p99 也没有改善。它只丢弃进程页表映射引用，不是通用的磁盘读节省策略。
- **pread + 有界行缓存 [E1]**：缓存容量可由应用明确限定；两类分布的 RSS 都低于预算。均匀随机下数据读入量与 MADV_RANDOM 接近，但 p50 约 122 us；当前数据表明它适合把驻留上限交给 loader 控制，不能据此声称无页缓存、无缺页或一定最低尾延迟。

## 可复现命令

权重必须预先存在且 SHA 完全一致；命令不会下载权重。运行基准会读取 shard 正文。

```bash
sha256sum /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/model-00001-of-00033.safetensors
python3 runtime/vllm_ascend/_310p/models/qwen4/ple_memory_bench.py \
  --config /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/config.json \
  --weights /tmp/qwen4-loader-ple-20261204.3gjR5Z5m/model-00001-of-00033.safetensors \
  --text README.md \
  --text reports/qwen4-loader-ple-20261204.md \
  --budget-bytes 268435456 \
  --pressure-bytes 4294967296 \
  --queries 100000 > /tmp/qwen4-ple-memory-bench-20261204.json
python3 -m unittest discover -s tests -p 'test_qwen4_loader_ple.py' -v
```

## 验证与范围

- **[E1]** `python3 -m unittest discover -s tests -p 'test_qwen4_loader_ple.py' -v`：8 tests，全部通过；包含四策略读取相同 BF16 row，以及 DONTNEED 跨 4 MiB 段时受段预算约束。
- **[E1]** `python3 -m py_compile runtime/vllm_ascend/_310p/models/qwen4/ple_memory_bench.py tests/test_qwen4_loader_ple.py` 通过；`git diff --check` 通过。
- **[E2]** 基准开始前检查并复核 shard SHA-256；仅读取这一个本地文件。没有再下载任何权重。
- **[E3]** RSS 采样、`read_bytes`、fault 计数会受内核版本、存储设备、后台负载和页缓存状态影响；延迟是当前主机的 CPU + 文件读取路径结果，不可直接外推到生产节点。

## 未决项

1. tokenizer 不可用；须以获准的真实文本和相同 Qwen4 tokenizer 生成 row ID 序列后复测，当前主要口径是弱近似。
2. 真实文件只覆盖 shard 0..11；其余 116 个 shard 的跨文件访问、全量 PLE 工作集和多 rank page cache 未覆盖。
3. 没有将 benchmark 放进内存受限 cgroup；4 GiB 压力消耗已观测，但不是接近 OOM 的主机压力条件。
4. `POSIX_FADV_DONTNEED` 是建议而非冷设备缓存保证；如需设备层读放大定量结论，需结合块设备/文件系统计数器并做冷缓存控制。
5. 有界 pread cache 目前是 benchmark 策略，不是正式 runtime 集成；本报告不改变 loader 接口、默认配置或生产策略。

本次只完成 CPU 内存策略预研，不能表述为全量 PLE 验收。

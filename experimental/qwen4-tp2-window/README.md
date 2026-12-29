# Qwen4 W8 TP2: 310P3 window experiment / 长窗实验

仅供隔离复测。不更改 Preview 2、正式变体或站点服务。TP2 两芯单槽，
不等于两路并发。只测文本、贪心、关闭思考、FP16 KV、K0、无 APC。
不能以此替代 262144 / 4 序列在线规格。没有发布新镜像。

Isolated experiment, not a release. Uses the W8 TP2 path inside the pinned
local Preview 2 overlay, **not** the first public short-window image or TP1
weights. No new default, model alias, network listener on the host or site
changes. Input includes the rendered template. Independent ceilings of
81,920 input and 2,048 output tokens are enforced before inference.

## Reproduction / 复测

Atlas 300I DUO, physical card 8, logical devices 0 and 1, driver 26.1.1,
CANN 9.3.0.P036, vLLM 0.35.0. Local image ID used for all TP2 measurements:
`4b2db0848d27546b5d57686cc1c3f932c24a885c6701a95f9fad18752979af4c`.
The alternate import ID allowed by the launcher was not measured here.
Use the standalone W8A8 bundle at revision
`07766dec60af1e7cb6fdea95a28a4ec17be64918`. The launcher checks the pinned
manifest, files and overlay, acquires advisory locks, and requires idle chips.
It is specific to the lab device mapping. Run only on a reserved idle card.

```bash
# From this directory, MODEL set to an absolute path outside the repository
export MODEL
bash run.sh                # exact-length retrieval ladder
bash run.sh --boundary     # forced full decode, then normal 4K retrieval
bash run.sh --http-smoke   # in-container HTTP and disconnect replay
# Optional: --serve holds loopback in the isolated container (30 min cap).
# Host-only tests with torch and aiohttp:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 python3 -B -m unittest discover -v -s .
```

## Measurement / 2026-12-29 实测

原路径 4K、16K 通过，32K 触发 Top8 行数限制。仅对超过 16K 的 W8
预填充做分块，每块 4096 至 8192 行，按块重算共享专家组末端；
完整输出仍使用原来的 TP 归并。未改解码路径。下列各档使用同一组
合成中文事实，不能代替独立样本的准确率，也不能推断长期稳定性。

Unmodified prefill failed at 32,768 (Top8 projection and merge limits).
The worker scopes tiling to the prefill module. TTFT is engine first-token
latency, not process startup; decode span excludes the first token.

| Input | Prior TTFT s | Tiled profile TTFT s | Span s (12 intervals) |
|---:|---:|---:|---:|
| 4096 | 5.051 | 5.018 | 0.678 |
| 16384 | 11.892 | 11.730 | 0.678 |
| 32768 | failed | 25.380 | 0.674 |
| 65536 | | 51.860 | 0.673 |
| 81920 | | 65.238 | 0.676 |
| 4096 replay | | 2.226 | 0.671 |

All six natural answers, both prior short outputs and the post-boundary replay
matched the same 13-token SHA256 (JSON array using Python default separators):
`ec62a1f9d4fe7f3e9143e6c944c251d7c929579438d0fa06456811a7122b9f29`.
Peak allocated on each rank at 81,920 in this ladder: 29,917,190,656 bytes
(allocator metric, not total device memory). Short timings are single samples.

Separate fresh process: 81,920 + 2,048 forced past EOS for **capacity only**.
TTFT 68.107 s, 2,047 intervals in 114.519 s (17.87 tokens/s), no preemption
or corruption reported. Both ranks: captured graph, slot 83,966, length
83,967, 2,047 decode waves. 4K replay TTFT 2.263 s. Clean shutdown.

## HTTP subset / 接口范围

容器内回环地址 127.0.0.1:8000。只接受模型名 qwen4。Chat 和 Responses
均验证流式和非流式文本；支持 Agent 的分段文本、store=false 和
output_text.done 先于 completed。忙时返回 429，不是排队或并发推理。
工具、多模态、非零温度、其他扩展参数不支持。没有接入生产网关。

Single owner, one sequence. Smoke passed: health, model discovery, invalid
budget, temperature, tools and oversized prompt (400), busy rejection (429),
disconnect after a nonempty delta, recovery, Chat SSE and Responses SSE
text reconstruction and terminal events. A non-streamed Responses request
with explicit system/user/assistant/user history recalled the earlier code
(30,964 in, 5 out, 24.906 s round trip). This is full-history replay, not
server-side state or incremental KV reuse. Cancellation is checked between
engine steps, not during a single long prefill. Text only; the image also
reported the optional torchcodec module absent during startup.

Pending before promotion: real meeting quality and latency distributions,
mixed traffic and soak, tool and sampling contracts, gateway compatibility,
driver-specific validation, packaged release gates and rollback rehearsal.

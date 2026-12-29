# Experimental Research Preview 2 — Source Release

[English](README.en.md) · [构建清单](../../../runtime/qwen4_window/README.md) · [首版](../preview/RUN.md)

仅发布源码，不发布新镜像。80K+2048 为主档，96K+512 为显式实验档。适用 Atlas 300I DUO 的一颗 310P3、TP1、Eco W4、FP16 KV、单槽、K0、离线文本、贪心、关闭思考、MTP 和 APC。不是 HTTP、并发、多轮或 MRv2 交付。输入含完整对话模板；超长拒绝，不截断。不要根据回答预算放宽输入上限。

[2026-12-29 独立复测](replay.md)：两档各两次长短交替、首版 W8 TP2 对照、复算入口与上线限制。

## 从源码运行

1. 使用已分配的空闲 310P3、Linux x86-64 和 rootless Podman。验证组合为驱动 26.1.1、CANN 9.3.0.P036、vLLM 0.35.0。按 [ascend310p-kernels 53cb8385f0d956efd8856aa343c4b97911298fb9](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md) 构建七对长窗库。
2. 按[离线构建步骤](../../../runtime/qwen4_window/README.md)准备 OPP、Torch 扩展、本地镜像和缓存，导出 BF、ECO、BANKS、WINDOW_IMAGE 和 OPP。显式选择本地构建的 9.3 OPP。镜像 ID 不同须按[登记步骤](../../../runtime/qwen4_window/BUILD.md)核验等价构建并导出 WINDOW_BUILD。
3. 用 `npu-smi info -m` 确认分配给自己的 Chip Logic ID，设置 DEVICE_ID。入口使用协作式设备锁，检查整卡空闲并校验全部权重分片。预检需要读取完整输入，不执行生成。每次启动新进程，标准输入为 UTF-8 文本。

```bash
w=runtime/qwen4_window
export OPP_VERSION=9.3
bash "$w/serve-once.sh" w4-long 32 --check
printf '%s' 'Reply with the digit for two plus three.' | bash "$w/serve-once.sh" w4-long 32
bash "$w/serve-once.sh" w4-long 2048 < question.txt
```

## 实测边界

自然停止的合成检索，单次测量，含停止符，解码按首末 token 之间的间隔计。两道 96K 题不是同一题重排。不是通用质量保证或版本加速对照。

| Input | Output limit | Generated | TTFT (s) | Decode (token/s) | Result |
|---:|---:|---:|---:|---:|---|
| 81920 | 2048 | 1120 | 91.24 | 15.60 | 60/60, stop |
| 98304 | 512 | 260 | 112.95 | 14.97 | 36/36, stop |
| 98304 | 512 | 260 | 111.49 | 14.97 | 36/36, stop |

强制定长另测：81920+2048 和 98304+512 均到达总容量，分别回放 2047 / 511 次，结束原因为 length；不评价忽略 EOS 后的答案。96K 不支持再加 2048。80K 首条与先运行 4K 后的整芯最小空闲采样分别约 8306 / 4960 MB；96K 后续长请求曾仅剩 1991 MB。解码会话常驻，勿将采样值视作显存承诺。

### 连续请求：历史 OPP 9.1

每档独立进程，按 4096 → 满窗 → 4096 → 满窗串行测试。短请求自然停止于 260，长请求强制达到预算。下表列出整芯空闲采样最低值和长请求分配峰值。D4 冷首条与 D5 连续测试使用不同审阅镜像，长请求输入与输出 token 摘要相同。每档两次长请求的分配和预留峰值相同。短请求返回后，预留池仍占用显存。96K 默认关闭，仅显式选择 `w4-extended`，切换档位须重启进程。单槽测试仅覆盖这组串行请求。

| Input + output | Cold D4 (MB) | D5 long 1 (MB) | D5 long 2 (MB) | D5 peak allocated (B) |
|---|---:|---:|---:|---:|
| 81920 + 2048 | 8293 | 4920 | 4919 | 38174560256 |
| 98304 + 512 | 5747 | 2132 | 2132 | 40795342848 |

### OPP 9.3：推荐本地构建

冷首条与四请求序列采用不同本地构建，长请求的提示和输出 token 摘要与基准一致。4096 输入自然停止于 260 个输出 token；满窗强制定长，不计质量分。两次长请求的已分配、预留、两项峰值、KV 和索引字节数差值均为零。两档退出后设备占用都回到 1568 MB。表内为采样最小空闲显存，不是保证值。第二次短请求未释放预留池，96K 仍须显式选择。

| Input + output | Cold (MB) | 4K (MB) | Full (MB) | 4K (MB) | Full (MB) | Peak allocated (B) |
|---|---:|---:|---:|---:|---:|---:|
| 81920 + 2048 | 8292 | 15175 | 4919 | 4919 | 4919 | 38174560256 |
| 98304 + 512 | 5751 | 15261 | 2131 | 2132 | 2131 | 40795342848 |

## 外部依赖与回退

WY 来自固定基础镜像，Torch 扩展和 9.3 OPP 在本地构建。9.1 只作历史参考，不自动回退。见[构建记录和分发边界](../../../runtime/qwen4_window/BUILD.md)与 [NOTICE](../../../NOTICE)。回滚时退出进程，移除长窗挂载，恢复[首版固定镜像和原配置](../preview/RUN.md)，首版 4096 上限不变。

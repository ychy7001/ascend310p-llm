# Qwen4 310P3 预览镜像：离线推理复现

2026-12-27，实验预览。[W8 独立权重](https://www.modelscope.cn/models/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P)
和配套镜像已上传，见[性能、覆盖和限制](README.md)。
W8 请锁定下列提交并完整校验；W4 直接取 Eco-Tech，使用者自行重排，不分发额外副本。

**Experimentally verified**：310P3 上固定镜像、本地重建的两种权重、两条 K0 单题和
四条离线合成基准通过。另从全新目录匿名拉取镜像全部 20 层并核对摘要，
W8 远端逐项核对，匿名下载分词器并抽检权重。**Source-code verified**：下面按相同入口组织；
整套从外部空缓存下载、转换到推理尚未联测。未包含在线 API、长窗或 APC。
主机需要 x86_64、兼容 310P3 驱动、Podman、设备权限及 registry 拉取权限。
下列 Bash 命令在同一会话执行，只选需要的权重档位。别把凭证放进命令或镜像。

## 镜像

```bash
set -euo pipefail
IMAGE=registry.cn-hangzhou.aliyuncs.com/meetai/llm-service-vllm-ascend@sha256:81ce937ccde58f34ac36c806c1ee10c3617cddd7fce4378746f21db93ebd3144
podman pull "$IMAGE"
test "$(podman image inspect "$IMAGE" --format '{{.Id}}')" = e190e7f7efd4aaea409b7f945f5c27e509707a9e5751dc717de21e6a5ef182aa
podman run --network none --pull=never --rm "$IMAGE" --help
```

2026-12-27 已在实验机验证无需登录即可按摘要读取。拉取被拒绝先核对当前仓库权限；
不要退回未固定的 nightly。镜像已经包含 CANN 9.2.1、
vLLM 0.32.0 和自有算子，勿再覆盖运行时目录。模型和宿主驱动不在镜像中。

## W8A8 TP2

用 ModelScope 的固定 revision 下载完整目录（包括分词器和自定义 Python 文件），
确认信任代码来源。独立包约 79.25 GB，无需另取 BF16。若用 Git LFS，以下先跳过
自动下载再按固定提交拉取，下载意外中断时只重做 `git lfs pull` 和校验；
本地 .git/lfs 和工作树可能分别占用约 79 GB。

```bash
MODEL="$PWD/qwen4-w8"
REV=07766dec60af1e7cb6fdea95a28a4ec17be64918
git lfs version
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://www.modelscope.cn/ychy7001/Qwen4-35B-A3B-W8A8-MTP-310P.git "$MODEL"
git -C "$MODEL" lfs install --local
GIT_LFS_SKIP_SMUDGE=1 git -C "$MODEL" switch --detach "$REV"
test "$(git -C "$MODEL" rev-parse HEAD)" = "$REV"
git -C "$MODEL" lfs pull
(
  cd "$MODEL"
  echo 'bf40a210915e341e06427573c42ae20ac37eaacec63e962a7953fb2e1d5a5ad2  SHA256SUMS' | sha256sum -c -
  sha256sum -c --quiet SHA256SUMS
)
profile=w8
mounts=(--device /dev/davinci1 -e ASCEND_RT_VISIBLE_DEVICES=0,1
        -v "$MODEL:/source:ro" -v "$MODEL:/banks:ro")
```

## W4A8 TP1

单独获取 [Eco-Tech W4A8](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8)
的 `2b3c63170839dd188025a5aaf96d73336fde2e49` 和
[Qwen 原模型](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B)
的 `04cbdb17f3178938b2528c7056c7115056fa285c`。以下假设二者已校验并分别放在
当前目录的 eco 与 original 下。CPU 重排用全新目录，生成 40 层 N16/G128；
不要拿部分层的 diagnostic.json 启动。缓存不能取代这两个模型目录。

```bash
ECO="$PWD/eco"
SOURCE="$PWD/original"
test -f "$ECO/quant_model_weights.safetensors.index.json"
test -f "$SOURCE/config.json"
CACHE=$(mktemp -d "$PWD/eco-cache-XXXXXXXX")
podman run --network none --pull=never --rm -v "$ECO:/source:ro" -v "$CACHE:/out" \
  "$IMAGE" cache-eco --source /source --output /out/banks --workers 4
(
  cd "$CACHE/banks"
  echo '593f7c8e586922adf1cb6454cf4d4a1aad3951db5887360ca2dcd15094418d5a  manifest.json' | sha256sum -c -
  python3 -c 'import json; m=json.load(open("manifest.json")); print("\n".join(h+"  "+n for n,h in m["files"].items()))' | sha256sum -c --quiet -
)
profile=w4
mounts=(-e ASCEND_RT_VISIBLE_DEVICES=0 -v "$SOURCE:/source:ro"
        -v "$ECO:/eco:ro" -v "$CACHE/banks:/banks:ro")
```

## 推理

先看 `npu-smi info` 和 `podman ps`，确认指定芯片无人使用且映射正确。
下例假设编号为 0、1，W4 只用 0。仅在设备空闲并已分配给自己时执行，一次一组。

```bash
run_preview() {
  podman run --rm --network none --pull=never --group-add keep-groups --shm-size 4g \
    --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
    -v /usr/local/dcmi:/usr/local/dcmi:ro -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    "${mounts[@]}" "$IMAGE" "$@"
}
run_preview "${profile:?select w4 or w8}" --max-tokens 8 'What is 2 + 3? Reply with just the digit.'
```

应有单独一行 `5`。合成复测可分别运行 `run_preview "$profile-b1"` 与
`run_preview "$profile-b8"`，查看 `PREVIEW` 记录，按[统计口径](README.md)
分别报告 TTFT、解码、generate。不要混用历史高分。默认短档总容量 1024，K0。
需要试验单流 MTP 时在提示词之前另外传入 `--mtp 1 --decode-kit /kit`（W4）
或 `--mtp 3 --decode-kit /kit`（W8）。遇到输出差异先移除这两个选项、用相同
输入复核 K0；[配对质量](README.md)已观察到截断和格式变化。

## 复测与校验

在仓库根使用上方同一 Bash 会话，按已选档位运行。不要上传原始日志。

```bash
LOGS=$(mktemp -d)
for batch in 1 8; do
  run_preview "$profile-b$batch" 2>&1 | tee "$LOGS/$profile-b$batch.log"
done
python3 docs/qwen4/preview/compare.py "$LOGS/"*.log
```

[脚本](compare.py)先复算四行封装基线，再输出 replay。它检查合成输入与全部输出指纹、
五轮顺序、固定长度、MTP 计数和计时区间，不判定硬件或吞吐等价。指纹不同应保留差异，
核查模型 revision、镜像、驱动、芯片映射和环境；不要选择性丢弃某一轮。
不同设备/软件上的输出差异不一定是故障，指纹一致也不保证任务正确。

## 可选：单流累计开关复测

仅针对上面固定摘要的镜像。保持 `profile`、`mounts` 和 `run_preview` 不变。
在仓库根目录挂载[驱动](stages.py)和[环境脚本](stages.sh)，每档独立容器。
与记录版使用相同开关和计时循环，但不输出 token ID；无法据此推回首个差异位置。
以下为源码核对的复测入口，公开精简版尚未在外部干净环境重跑。检查芯片空闲后串行执行。

```bash
(
  set -euo pipefail
  case "$profile" in w4) tp=1 ;; w8) tp=2 ;; *) exit 2 ;; esac
  out=$(mktemp -d)
  printf 'logs: %s\n' "$out"
  mounts+=(-v "$PWD/docs/qwen4/preview:/stages:ro" --entrypoint /bin/bash)
  for stage in base vector kit mtp; do
    run_preview /stages/stages.sh "$tp" "$stage" > "$out/$stage.log" 2>&1
  done
  python3 -B docs/qwen4/preview/cumulative.py "$profile" "$out"
)
```

本地对照先复算固定报告，再检查四份日志的输入、输出、阶段、解码计数与构图绑定。
若输出摘要与记录不同，单列为不同结果，不作为同一组复测。请勿发布原始日志。

## 从 BF16 导出 W8（可选）

只需运行 W8 时可直接下载上述成品。自行导出需另取上述原模型，使用 CPU 及全新目录；
原验证环境为 Python 3.12、torch 2.10.0+cpu、safetensors 0.8.0。保留原模型、导出分片和
独立包三份空间。在仓库根执行：

```bash
SOURCE="$PWD/original"
OUT=$(mktemp -d "$PWD/export-XXXXXXXX")
pins="$PWD/tools/qwen4_bf16.sha256"
(cd "$SOURCE" && sha256sum -c --quiet "$pins")
python3 tools/export_qwen4_w8.py "$OUT/banks" --source "$SOURCE"
python3 tools/export_qwen4_w8.py "$OUT/banks" --verify
python3 tools/bundle_qwen4_w8.py --source "$SOURCE" --banks "$OUT/banks" --output "$OUT/model"
(
  cd "$OUT/model"
  echo 'bf40a210915e341e06427573c42ae20ac37eaacec63e962a7953fb2e1d5a5ad2  SHA256SUMS' | sha256sum -c -
  sha256sum -c --quiet SHA256SUMS
)
```

将 W8 挂载示例中的 MODEL 改成 "$OUT/model" 并重新设置 mounts。此包仅支持本项目的
文本 worker，保留原始 PLE 和 MTP 张量，不是通用 Transformers 权重。

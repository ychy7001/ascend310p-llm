# Experimental Research Preview 2 — Source Release

[中文](../../docs/qwen4/window/README.md) | [English](../../docs/qwen4/window/README.en.md) | [Component inventory](DEPENDENCIES.md)

One 310P3, TP1, FP16 KV, greedy K0, APC off. No MTP, concurrency, HTTP or persistent service.
Input limits include the chat template. These are ceilings, not guaranteed answer lengths.

| profile | maximum input | output budget | total positions |
|---|---:|---:|---:|
| w4-long | 81920 | 1–2048 | 83968 |
| w4-extended | 98304 | 1–512 | 98816 |

## Build from source / 源码构建

Use Linux x86-64, Python 3.11+, Git, Bash, GNU tools and rootless Podman with keep-groups support.
Use the pinned local [base](DEPENDENCIES.md); it supplies WY, compiler and third-party build tools.
In [ascend310p-kernels 53cb8385f0d956efd8856aa343c4b97911298fb9](https://github.com/Luoshu-Intelligent-Computing/ascend310p-kernels/blob/53cb8385f0d956efd8856aa343c4b97911298fb9/build/window/README.md) run the linked build recipe
(7 pairs, not the short profile). In that shell set `export KERNELS="$PWD" KIT="$out/build"`
from the kernels root, then switch to the LLM repository root. Use trusted inputs.
Do not import libraries from another profile.

```bash
set -euo pipefail
w=runtime/qwen4_window
work=$(mktemp -d)
rev=0637d3baa6bc2000ba6433b301f233c6516847b4
curl -qfsSL --proto '=https' -o "$work/int4.tar.gz" "https://codeload.github.com/opensensor/vllm-ascend/tar.gz/$rev"
git init -q "$work/catlass"
git -C "$work/catlass" fetch --no-tags --depth=1 https://gitcode.com/cann/catlass.git 41bf90da655bba3c66d0acd7e00abe33960ecfd6
bash "$w/build-opp.sh" "$work/int4.tar.gz" "$work/catlass" "$work/fresh"
export OPP="$work/fresh/products/opp/vendors/custom_transformer" OPP_VERSION=9.3
bash "$w/assemble-int4.sh" "$work/fresh/community/csrc" "$work/inputs"
bash "$w/build-int4.sh" "$work/inputs" "$work/extension"
bash "$w/build-image.sh" "$KERNELS" "$KIT" "$work/extension/products/qwen36_int4_custom.so" "$work/review" --build
WINDOW_IMAGE=$(cut -d' ' -f1 "$work/review/image")
export WINDOW_IMAGE
python3 -B "$w/local_image.py" "$work/review"
export WINDOW_BUILD="$work/review"
```

Only the download steps require a network. The OPP builder overlays 26 checked inputs including
the CHANNEL_ACCUM MTE3_V synchronization. Fixed temporary compiler paths are **inside containers**.
The installed 9.3 tree is external, not baked into the image. Select it explicitly. 9.1 is
only a historical reference for operators already holding a matching installation. No implicit downgrade.
Build into fresh directories. Changes to the base manifest or builder can change the config ID;
registration requires an exact execution and layer match, regardless of the tag. See [build record](BUILD.md).

## Data and launch / 数据与启动

Obtain the exact [BF16 and Eco revisions](../../docs/qwen4/preview/RUN.md) separately.
Export BF and ECO as absolute model directories. Build the complete cache in a fresh location
with Torch and safetensors from the pinned base (no NPU). The three weight mounts must be
self-contained; links outside a mount are not available inside the container.

```bash
base=c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add
mkdir "$work/cache"
podman run --rm --network none --pull=never --entrypoint python \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -v "$PWD:/repo:ro" -v "$ECO:/source:ro" \
  -v "$work/cache:/out" "$base" -B /repo/tools/cache_qwen4_eco.py --source /source --output /out/banks --workers 4
export BANKS="$work/cache/banks"
npu-smi info -m
export DEVICE_ID=0  # replace with the assigned Chip Logic ID
bash "$w/serve-once.sh" w4-long 32 --check
printf '%s' 'Reply with the digit for two plus three.' | bash "$w/serve-once.sh" w4-long 32
# Optional, separate process:
bash "$w/serve-once.sh" w4-extended 512 < question.txt
```

Use an exclusively assigned idle card. The wrapper resolves one logic ID, locks its Linux
sysfs inode across cooperating launches, checks card idleness and verifies weights, cache,
OPP and payload. This advisory lock does not replace device allocation. The hash pass reads
all shards on each launch. DRIVER, DCMI and INSTALL_INFO can override host sources for the
standard driver directory, DCMI directory and install metadata file. All mounts are read-only.
Input is UTF-8 text; diagnostics may mix with output. Over-limit inputs fail without truncation.
Stop the process before switching profiles or restoring the [first preview](../../docs/qwen4/preview/RUN.md).
No external data, SDK or binaries are shipped here.

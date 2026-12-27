#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run locally with previously obtained sources and the pinned base.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
out=$(realpath -m "$3")
id=c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add
test "$(podman image inspect "$id" --format '{{.Id}}')" = "$id"
python3 -B "$here/prepare-community.py" "$1" "$2" "$out"
mkdir "$out/products"
podman run --network none --pull=never --rm --cpus 3 --memory 13g --timeout 840 \
    -e MAX_JOBS=3 -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 --entrypoint bash \
    -v "$out/community:/inputs:ro" -v "$out/products:/out" "$id" -ec '
source /usr/local/Ascend/cann-9.3.0.P036/set_env.sh
cp -a /inputs /tmp/community
cd /tmp/community/csrc
third=/vllm-workspace/vllm-ascend/csrc/third_party
cp -a "$third"/{abseil-cpp,ascend_protobuf,json,makeself,pkg} third_party/
find third_party -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >/out/third.sha256
echo "0cb6ac25a77b397cb9d63184e74ee4ac115325dadf74c7cbdd3257b65aed92ca  /out/third.sha256" |sha256sum -c -
export CPATH=$PWD/third_party/catlass/include:${CPATH:-}
bash build.sh --pkg --ops="qwen_w4_a8_int4_matmul_v310;qwen_w4_a8_pack_v310;qwen_w4_a8_swiglu_pack_v310" --soc=ascend310p
installers=(build/cann-ops-transformer*.run)
test "${#installers[@]}" = 1
bash "${installers[0]}" --install-path=/out/opp
' > "$out/build.log" 2>&1
opp=$out/products/opp/vendors/custom_transformer
python3 -B "$here/verify_opp.py" "$opp" 9.3
printf '%s\n' "$opp"

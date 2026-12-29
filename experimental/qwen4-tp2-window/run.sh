#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
lab=$(dirname "$(realpath "$0")")
model=$(realpath "${MODEL:?Supply the verified standalone W8 directory}")
image=${WINDOW_IMAGE:-4b2db0848d27546b5d57686cc1c3f932c24a885c6701a95f9fad18752979af4c}
case "$image" in
  4b2db0848d27546b5d57686cc1c3f932c24a885c6701a95f9fad18752979af4c|f73776a29c2c6bd1cc6702e21ad53893f7db69bae7dc1357745cd5356ea1bbd5) ;;
  *) exit 2 ;;
esac
test "$(podman image inspect "$image" --format '{{.Id}}')" = "$image"
for dev in 0 1; do
  npu-smi info -m | awk -v d="$dev" '$1==8 && $2==d && $3==d && $4=="Ascend" && $5=="310P3"{n++} END {exit n!=1}'
done
exec 6</sys/dev/char/511:1
exec 7</sys/dev/char/511:0
exec 8>>"$HOME/.qwen4-device.lock"
exec 9>>"$HOME/ascend-lab-runtime/.qwen4-device.lock"
for fd in 7 6 8 9; do flock -n "$fd"; done
idle() { npu-smi info | grep -F 'No running processes found in NPU 8'; }
idle
(
  cd "$model"
  echo 'bf40a210915e341e06427573c42ae20ac37eaacec63e962a7953fb2e1d5a5ad2  SHA256SUMS' | sha256sum -c -
  sha256sum -c --strict --quiet SHA256SUMS
)
idle
podman run --rm --pull=never --network none --timeout 1800 --group-add keep-groups --shm-size 4g \
  --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$model:/weights:ro" -v "$lab:/lab:ro" \
  -e ASCEND_RT_VISIBLE_DEVICES=0,1 --entrypoint /bin/bash "$image" /lab/start.sh "$@"
idle

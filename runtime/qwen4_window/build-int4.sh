#!/usr/bin/env bash
# BUILD_ROOT is an empty destination. Pass --root/--runroot options after the two arguments.
set -euo pipefail
umask 077
src=$(realpath -e "$1")
out=$(realpath -m "$2")
shift 2
engine=(podman "$@")
id=c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add
test "$("${engine[@]}" image inspect "$id" --format '{{.Id}}')" = "$id"
mkdir "$out" "$out/work" "$out/products"
here=$(dirname "$(realpath "$0")")
while read -r hash name; do
 (cd "$src" && cp --parents "$name" "$out/work")
done < "$here/INT4.sha256"
(cd "$out/work" && sha256sum -c "$here/INT4.sha256")
"${engine[@]}" run --rm --pull=never --timeout 420 --network none --cpus 2 --memory 9g \
 -v "$out/work:/work:ro" -v "$out/products:/out" -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
 -e MAX_JOBS=2 --entrypoint /bin/bash "$id" -ec '
 source /usr/local/Ascend/cann-9.3.0.P036/set_env.sh
 cd /work
 mkdir /tmp/ext
 python3 -B build_qwen36_int4_extension.py --community-root /vllm-workspace/vllm-ascend --build /tmp/ext
 cp /tmp/ext/{qwen36_int4_custom.so,build.ninja} /out/
 ' > "$out/build.log" 2>&1
cd "$out/products"
sha256sum qwen36_int4_custom.so
echo 'b7f00d47ffd908a4c9cd3e328af1cc5800183600a74cad822290c551e125ae05  qwen36_int4_custom.so' | sha256sum -c -
touch ../verified

#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: bash build-image.sh KERNELS KIT EXT FRESH_OUTPUT [--build]
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
llm=$(realpath "$here/../..")
kernel=$(realpath -e "$1")
kit=$(realpath -e "$2")
ext=$(realpath -e "$3")
out=$(realpath -m "$4")
[[ $# == 4 || ( $# == 5 && $5 == --build ) ]] || exit 2
dst=$out/payload
mkdir "$out" "$dst" "$dst/kit" "$dst/review"
cp "$here/Containerfile" "$out/"
cp "$here"/{entry.sh,Containerfile} "$llm/NOTICE" "$dst/"
cp "$llm/LICENSE" "$dst/review/llm.LICENSE"
cp "$kernel/LICENSE" "$dst/review/kernels.LICENSE"
cmp "$kernel/build/window/LIBRARIES.sha256" "$here/LIBRARIES.sha256"
cp "$kernel"/build/window/{SOURCES.sha256,LIBRARIES.sha256} "$dst/review/"
cp "$llm/docs/qwen4/preview/SOURCES.md" "$here"/{INT4.sha256,runtime.json,OPP*.sha256,verify_opp.py,DEPENDENCIES.md,build-image.sh} "$dst/review/"
for profile in w4-long w4-extended; do
    python3 -B "$here/stage.py" "$profile" "$dst/$profile"
done
while read -r _ path; do
    (cd "$kit" && cp --parents "$path" "$dst/kit/")
done < "$here/LIBRARIES.sha256"
cp "$ext" "$dst/qwen36_int4_custom.so"
cd "$dst"
(cd kit && sha256sum --quiet -c ../review/LIBRARIES.sha256)
echo 'b7f00d47ffd908a4c9cd3e328af1cc5800183600a74cad822290c551e125ae05  qwen36_int4_custom.so' | sha256sum --quiet -c -
find . -type d -exec chmod 700 {} +
find . -type f -exec chmod 600 {} +
find . -name '*.so' -exec chmod 700 {} +
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > ../files.sha256
cp ../files.sha256 sha256
cd "$out"
sha256sum files.sha256
if [[ ${5:-} == --build ]]; then
    id=c1b5e010d3cb04d31e2de254766b1345cbaa476096d123b26620cee13dd53add
    test "$(podman image inspect "$id" --format '{{.Id}}')" = "$id"
    podman build --no-cache --format oci --timestamp 1798329600 --network none --pull=never \
        --http-proxy=false --build-arg "BASE=$id" --iidfile id .
    podman run --rm --network none --pull=never "$(cat id)" check
    podman image inspect "$(cat id)" --format '{{.Id}} {{.Digest}}' | tee image
fi

#!/usr/bin/env bash
# Arguments: path to a verified external csrc tree, new output directory.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
repo=$(realpath "$here/../..")
community=$(realpath -e "${1:?external csrc}")
out=$(realpath -m "${2:?new output}")
mkdir "$out"
while read -r digest name; do
  case "$name" in
    gmm/*down_reduce*) base=$community ;;
    gmm/*) base=$repo/native-overlay/csrc ;;
    *) base=$repo/tools ;;
  esac
  (cd "$base" && cp --parents "$name" "$out/")
done < "$here/INT4.sha256"
(cd "$out" && sha256sum -c "$here/INT4.sha256")

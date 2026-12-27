#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
exec python3 -B "$(dirname "$(realpath "$0")")/serve.py" "$@"

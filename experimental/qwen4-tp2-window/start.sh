#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -e
cd /opt/window
sha256sum --quiet -c sha256
source /usr/local/Ascend/cann-9.3.0.P036/set_env.sh
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
source "$vendor/bin/set_env.bash"
export ASCEND_CUSTOM_OPP_PATH=$vendor
export LD_LIBRARY_PATH=$vendor/op_api/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/opt/window/w4-long:/lab:${PYTHONPATH:-}
exec python3 -Bu /lab/probe.py "$@"

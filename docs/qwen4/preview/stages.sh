#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Called inside the pinned container by the optional RUN.md diagnostic.
set -e
cd /tmp
source /usr/local/Ascend/cann-9.2.1/set_env.sh
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
source "$vendor/bin/set_env.bash"
export ASCEND_CUSTOM_OPP_PATH=$vendor
export LD_LIBRARY_PATH=$vendor/op_api/lib:$LD_LIBRARY_PATH
if [[ $1 == 1 ]]; then
    export ASCEND_CUSTOM_OPP_PATH=/int4/custom_transformer:$vendor
    export LD_LIBRARY_PATH=/int4/custom_transformer/op_api/lib:$LD_LIBRARY_PATH
fi
export PYTHONPATH=/opt/qwen4/benchmarks/ascend310p:/opt/qwen4/tools:/opt/qwen4/runtime/vllm_ascend/_310p/models:$PYTHONPATH
exec python3 -Bu /stages/stages.py "$@"

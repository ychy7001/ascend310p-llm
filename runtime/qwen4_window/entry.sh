#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -e
cd /opt/window
sha256sum --quiet -c sha256
case "${1:-}" in
  check) echo 'local payload OK'; exit 0 ;;
  w4-long|w4-extended) app=/opt/window/$1; shift ;;
  *) exit 2 ;;
esac
python3 -B review/verify_opp.py /opt/int4/custom_transformer "${OPP_VERSION:?select 9.3 or 9.1}"
source /usr/local/Ascend/cann-9.3.0.P036/set_env.sh
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
source "$vendor/bin/set_env.bash"
export ASCEND_CUSTOM_OPP_PATH=/opt/int4/custom_transformer:$vendor
export LD_LIBRARY_PATH=/opt/int4/custom_transformer/op_api/lib:$vendor/op_api/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$app:${PYTHONPATH:-}
exec python -Bu "$app/window.py" "$@"

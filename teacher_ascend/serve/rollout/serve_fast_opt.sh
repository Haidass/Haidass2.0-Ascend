#!/usr/bin/env bash
set -euo pipefail

TEACHER_ROOT=${TEACHER_ROOT:-/mnt/data1/mzy/haidass2_zh_chat/scripts/zh90}
OPT_ROOT=${OPT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
TP=${TP:-2}
if [[ "$TP" == 1 ]]; then
    DEFAULT_DEVICES=0
else
    DEFAULT_DEVICES=0,1
fi
export ASCEND_RT_VISIBLE_DEVICES=${DEVICES:-$DEFAULT_DEVICES}
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_MODELSCOPE=false
unset ASCEND_LAUNCH_BLOCKING

if [[ "${USE_GDN_OPT:-0}" == 1 ]]; then
    GDN_OVERLAY=${GDN_OVERLAY:-$OPT_ROOT/overlays/gdn_weight_cache/gdn.py}
    GDN_EXTENSION=${GDN_EXTENSION:-$OPT_ROOT/ascendc_gdn/gdn_decode_prepare_ext.cpython-312-aarch64-linux-gnu.so}
    [[ -s "$GDN_OVERLAY" && -s "$GDN_EXTENSION" && -s "$OPT_ROOT/overlays/sitecustomize.py" ]]
    export PYTHONPATH="$OPT_ROOT:$OPT_ROOT/overlays${PYTHONPATH:+:$PYTHONPATH}"
    export PHASE2_GDN_OVERLAY="$GDN_OVERLAY"
    export GDN_EXTENSION_PATH="$GDN_EXTENSION"
elif [[ "${USE_GDN_OPT:-0}" != 0 ]]; then
    printf 'USE_GDN_OPT must be 0 or 1\n' >&2
    exit 2
fi

set +u
for file in /usr/local/Ascend/{cann/ascend-toolkit,ascend-toolkit,cann}/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f "$file" ]]; then
        source "$file"
    fi
done
set -u

VENDOR_ROOT=${VENDOR_ROOT:-/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer}
if [[ -d "$VENDOR_ROOT" ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$VENDOR_ROOT${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    export LD_LIBRARY_PATH="$VENDOR_ROOT/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

ARGS=("$TEACHER_ROOT/teacher_fast.py" --model "${MODEL:-/weights}" --tensor-parallel-size "$TP"
      --max-num-seqs "${MAX_NUM_SEQS:-96}" --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}"
      --gpu-memory-utilization "${GPU_MEM_UTIL:-0.82}"
      --graph-mode "${GRAPH_MODE:-FULL_DECODE_ONLY}" --capture-sizes "${CAPTURE_SIZES:-1,2,4,8,16,32,64,96}")
if [[ "${QUANTIZATION:-}" == ascend ]]; then
    export HCCL_BUFFSIZE=1024
    ARGS+=(--quantization ascend)
fi
if [[ "${ENFORCE_EAGER:-0}" == 1 ]]; then
    ARGS+=(--enforce-eager)
fi
if [[ "${PREFIX_CACHING:-1}" == 0 ]]; then
    ARGS+=(--no-enable-prefix-caching)
fi
if [[ "${LANGUAGE_MODEL_ONLY:-1}" == 0 ]]; then
    ARGS+=(--no-language-model-only)
fi
if [[ -n "${HTTP_PORT:-}" ]]; then
    ARGS+=(--http-port "$HTTP_PORT" --http-host "${HTTP_HOST:-0.0.0.0}")
fi
if [[ "${HTTP_ONLY:-0}" == 1 ]]; then
    ARGS+=(--http-only)
fi
if [[ -n "${QUEUE_ROOT:-}" ]]; then
    ARGS+=(--queue-root "$QUEUE_ROOT")
fi

exec python3 -u "${ARGS[@]}"

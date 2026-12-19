#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC=$ROOT/csrc/teacher_gdn
A=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
PYTHON=${PYTHON:-/usr/local/python3.12.13/bin/python3}
BISHENG=${BISHENG:-$A/bin/bisheng}
BUILD=${BUILD_DIR:-$ROOT/build/teacher_gdn}
TORCH_HOME=$($PYTHON -c 'import torch; print(torch.__path__[0])')
TORCH_NPU_HOME=$($PYTHON -c 'import importlib.util; print(importlib.util.find_spec("torch_npu").submodule_search_locations[0])')
PY_INCLUDE=$($PYTHON -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
EXT_SUFFIX=$($PYTHON -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
ABI=$($PYTHON -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')

mkdir -p "$BUILD"
DEVICE_FLAGS=(--npu-arch=dav-2201 -std=c++17 -xasc -O2 -fPIC)
KERNEL_INCLUDES=(
    -I$A/aarch64-linux/asc/include
    -I$A/aarch64-linux/asc/include/basic_api
    -I$A/aarch64-linux/asc/include/adv_api
    -I$A/aarch64-linux/asc
)
HOST_INCLUDES=(
    -I$SRC
    -I$A/aarch64-linux/include
    -I$TORCH_HOME/include
    -I$TORCH_HOME/include/torch/csrc/api/include
    -I$TORCH_NPU_HOME/include
    -I$PY_INCLUDE
)

$BISHENG --version
$BISHENG "${DEVICE_FLAGS[@]}" "${KERNEL_INCLUDES[@]}" \
    -c "$SRC/gdn_decode_prepare.cpp" -o "$BUILD/gdn_decode_prepare.o"
$BISHENG "${DEVICE_FLAGS[@]}" "${KERNEL_INCLUDES[@]}" \
    -c "$SRC/gdn_decode_prepare_fp32.cpp" -o "$BUILD/gdn_decode_prepare_fp32.o"
$BISHENG "${DEVICE_FLAGS[@]}" "${HOST_INCLUDES[@]}" \
    -c "$SRC/gdn_launch.cpp" -o "$BUILD/gdn_launch.o"
g++ -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=$ABI \
    -DTORCH_EXTENSION_NAME=gdn_decode_prepare_ext "${HOST_INCLUDES[@]}" \
    -c "$SRC/gdn_extension.cpp" -o "$BUILD/gdn_extension.o"
g++ -shared "$BUILD/gdn_extension.o" "$BUILD/gdn_launch.o" \
    "$BUILD/gdn_decode_prepare.o" "$BUILD/gdn_decode_prepare_fp32.o" \
    -o "$ROOT/gdn_decode_prepare_ext$EXT_SUFFIX" \
    -L$TORCH_HOME/lib -ltorch -ltorch_cpu -ltorch_python -lc10 \
    -L$TORCH_NPU_HOME/lib -ltorch_npu \
    -L$A/aarch64-linux/lib64 $A/aarch64-linux/lib64/libascendc_runtime.a \
    -lascendcl -lruntime -lmsprofiler -lprofapi \
    -Wl,-rpath,$TORCH_HOME/lib -Wl,-rpath,$TORCH_NPU_HOME/lib \
    -Wl,-rpath,$A/aarch64-linux/lib64
sha256sum "$SRC/gdn_decode_prepare.cpp" "$SRC/gdn_decode_prepare_fp32.cpp" \
    "$ROOT/gdn_decode_prepare_ext$EXT_SUFFIX"

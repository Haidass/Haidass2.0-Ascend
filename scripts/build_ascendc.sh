#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
A=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.2.0-beta.2}
PYTHON=${PYTHON:-/opt/venvs/training/bin/python}
BISHENG=$A/bin/bisheng
BUILD=$ROOT/build/ascendc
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
    -I$A/aarch64-linux/asc
    -I$A/aarch64-linux/asc/include/highlevel_api
)
HOST_INCLUDES=(
    -I$ROOT/csrc/haidass
    -I$A/aarch64-linux/include
    -I$TORCH_HOME/include
    -I$TORCH_HOME/include/torch/csrc/api/include
    -I$TORCH_NPU_HOME/include
    -I$PY_INCLUDE
)

$BISHENG "${DEVICE_FLAGS[@]}" "${KERNEL_INCLUDES[@]}" \
    -c "$ROOT/csrc/haidass/haidass_kernels.cpp" -o "$BUILD/haidass_kernels.o"
$BISHENG "${DEVICE_FLAGS[@]}" "${HOST_INCLUDES[@]}" \
    -c "$ROOT/csrc/haidass/haidass_launch.cpp" -o "$BUILD/haidass_launch.o"
g++ -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=$ABI \
    -DTORCH_EXTENSION_NAME=haidass_ascend_c "${HOST_INCLUDES[@]}" \
    -c "$ROOT/csrc/haidass/haidass_extension.cpp" -o "$BUILD/haidass_extension.o"

g++ -shared "$BUILD/haidass_extension.o" "$BUILD/haidass_launch.o" \
    "$BUILD/haidass_kernels.o" -o "$ROOT/haidass_ascend_c$EXT_SUFFIX" \
    -L$TORCH_HOME/lib -ltorch -ltorch_cpu -ltorch_python -lc10 \
    -L$TORCH_NPU_HOME/lib -ltorch_npu \
    -L$A/aarch64-linux/lib64 $A/aarch64-linux/lib64/libascendc_runtime.a \
    -lascendcl -lruntime -lmsprofiler -lprofapi \
    -Wl,-rpath,$TORCH_HOME/lib -Wl,-rpath,$TORCH_NPU_HOME/lib \
    -Wl,-rpath,$A/aarch64-linux/lib64

sha256sum "$ROOT/haidass_ascend_c$EXT_SUFFIX"

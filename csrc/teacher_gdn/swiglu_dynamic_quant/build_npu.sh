#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TAG=${TAG:-cann9.0-npu}
BUILD=${BUILD_DIR:-$ROOT/build/$TAG}
CONTAINER=${CONTAINER:-vllm-ascend-ops}
ARTIFACT=swiglu_dynamic_quant_ext.cpython-312-aarch64-linux-gnu.so
SOURCES=(swiglu_dynamic_quant.cpp swiglu_launch.cpp swiglu_launch.h swiglu_extension.cpp build_npu.sh)

build_local() {
    local a=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}
    local python=${PYTHON:-/usr/local/python3.12.13/bin/python3}
    local bisheng=${BISHENG:-$a/bin/bisheng}
    local torch_home torch_npu_home py_include ext_suffix abi
    torch_home=$($python -c 'import torch; print(torch.__path__[0])')
    torch_npu_home=$($python -c 'import importlib.util; print(importlib.util.find_spec("torch_npu").submodule_search_locations[0])')
    py_include=$($python -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
    ext_suffix=$($python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    abi=$($python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
    local device_flags=(--npu-arch=dav-2201 -std=c++17 -xasc -O2 -fPIC)
    local kernel_includes=(
        -I$a/aarch64-linux/asc/include
        -I$a/aarch64-linux/asc/include/basic_api
        -I$a/aarch64-linux/asc/include/adv_api
        -I$a/aarch64-linux/asc
    )
    local host_includes=(
        -I$ROOT
        -I$a/aarch64-linux/include
        -I$torch_home/include
        -I$torch_home/include/torch/csrc/api/include
        -I$torch_npu_home/include
        -I$py_include
    )
    mkdir -p "$BUILD"
    "$bisheng" --version
    "$bisheng" "${device_flags[@]}" "${kernel_includes[@]}" \
        -c "$ROOT/swiglu_dynamic_quant.cpp" -o "$BUILD/swiglu_dynamic_quant.o"
    "$bisheng" "${device_flags[@]}" "${host_includes[@]}" \
        -c "$ROOT/swiglu_launch.cpp" -o "$BUILD/swiglu_launch.o"
    g++ -std=c++17 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=$abi \
        -DTORCH_EXTENSION_NAME=swiglu_dynamic_quant_ext "${host_includes[@]}" \
        -c "$ROOT/swiglu_extension.cpp" -o "$BUILD/swiglu_extension.o"
    g++ -shared "$BUILD/swiglu_extension.o" "$BUILD/swiglu_launch.o" \
        "$BUILD/swiglu_dynamic_quant.o" -o "$ROOT/swiglu_dynamic_quant_ext$ext_suffix" \
        -L$torch_home/lib -ltorch -ltorch_cpu -ltorch_python -lc10 \
        -L$torch_npu_home/lib -ltorch_npu \
        -L$a/aarch64-linux/lib64 $a/aarch64-linux/lib64/libascendc_runtime.a \
        -lascendcl -lruntime -lmsprofiler -lprofapi \
        -Wl,-rpath,$torch_home/lib -Wl,-rpath,$torch_npu_home/lib \
        -Wl,-rpath,$a/aarch64-linux/lib64
    sha256sum "$ROOT/swiglu_dynamic_quant.cpp" "$ROOT/swiglu_launch.cpp" \
        "$ROOT/swiglu_extension.cpp" "$ROOT/swiglu_dynamic_quant_ext$ext_suffix"
}

if [[ ${1:-} == --local ]]; then
    build_local
    exit 0
fi

if [[ -x ${BISHENG:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.0}/bin/bisheng} ]]; then
    build_local
    exit 0
fi

command -v docker >/dev/null
REMOTE_DIR=/tmp/ascendc_swiglu_quant_compile_$$
cleanup() {
    docker exec "$CONTAINER" rm -rf "$REMOTE_DIR" >/dev/null 2>&1 || true
}
trap cleanup EXIT
mkdir -p "$BUILD"
docker exec "$CONTAINER" mkdir "$REMOTE_DIR"
for source in "${SOURCES[@]}"; do
    docker cp "$ROOT/$source" "$CONTAINER:$REMOTE_DIR/$source" >/dev/null
done
{
    printf 'container=%s toolchain=CANN-9.0 bisheng device_run=false\n' "$CONTAINER"
    docker exec "$CONTAINER" bash "$REMOTE_DIR/build_npu.sh" --local
} 2>&1 | tee "$BUILD/compile.log"
docker cp "$CONTAINER:$REMOTE_DIR/build/$TAG/." "$BUILD/" >/dev/null
docker cp "$CONTAINER:$REMOTE_DIR/$ARTIFACT" "$ROOT/$ARTIFACT" >/dev/null
sha256sum "$ROOT/swiglu_dynamic_quant.cpp" "$ROOT/swiglu_launch.cpp" \
    "$ROOT/swiglu_extension.cpp" "$ROOT/$ARTIFACT" | tee "$BUILD/sha256.txt"

#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONTAINER=${CONTAINER:-vllm-ascend-ops}
COMPILER=${COMPILER:-ccec}
SOC_ARCH=${SOC_ARCH:-dav-c310-vec}
TAG=${TAG:-cann9.0-c310}
BUILD_DIR=${BUILD_DIR:-$ROOT/build/teacher_gdn/$TAG}
REMOTE_DIR=/tmp/ascendc_gdn_cpu_$$
SOURCE=$ROOT/csrc/teacher_gdn/gdn_decode_prepare.cpp

cleanup() {
    docker exec "$CONTAINER" rm -f "$REMOTE_DIR/gdn_decode_prepare.cpp" "$REMOTE_DIR/gdn_decode_prepare.o" >/dev/null 2>&1 || true
    docker exec "$CONTAINER" rmdir "$REMOTE_DIR" >/dev/null 2>&1 || true
}
trap cleanup EXIT

mkdir -p "$BUILD_DIR"
docker exec "$CONTAINER" mkdir "$REMOTE_DIR"
docker cp "$SOURCE" "$CONTAINER:$REMOTE_DIR/gdn_decode_prepare.cpp" >/dev/null
{
    printf 'container=%s compiler=%s soc_arch=%s\n' "$CONTAINER" "$COMPILER" "$SOC_ARCH"
    docker exec "$CONTAINER" sh -c '
        set -eu
        : "${ASCEND_HOME_PATH:?ASCEND_HOME_PATH is required}"
        "$1" --version
        "$1" -x cce --cce-aicore-only --cce-aicore-arch="$2" -O2 -std=c++17 \
            -I"$ASCEND_HOME_PATH/aarch64-linux/include" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/include" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/include/basic_api" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/include/adv_api" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/include/interface" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/include/utils" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/impl" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/impl/basic_api" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/impl/adv_api" \
            -I"$ASCEND_HOME_PATH/aarch64-linux/asc/impl/utils" \
            -c "$3" -o "$4"
    ' sh "$COMPILER" "$SOC_ARCH" "$REMOTE_DIR/gdn_decode_prepare.cpp" "$REMOTE_DIR/gdn_decode_prepare.o"
} 2>&1 | tee "$BUILD_DIR/compile.log"
docker cp "$CONTAINER:$REMOTE_DIR/gdn_decode_prepare.o" "$BUILD_DIR/gdn_decode_prepare.o" >/dev/null
sha256sum "$SOURCE" "$BUILD_DIR/gdn_decode_prepare.o" | tee "$BUILD_DIR/sha256.txt"

#!/usr/bin/env bash
set -euo pipefail

# Pinned upstream tensorflow/tflite-micro commit SHA.
TFLM_COMMIT="0afb6241d6e1e08e2f09efc4db2ba9eda538794c"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${TFLM_BUILD_DIR:-/tmp/biocase_tflm_build}"
MODEL_PATH="${1:-${REPO_ROOT}/reports/hardware_spike/esp32s3_dscnn_int8/dscnn_single_window_random_full_int8.tflite}"
ARENA_BYTES="${2:-262144}"

echo "Building pinned tflite-micro (${TFLM_COMMIT}) in ${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
if [ ! -d "${BUILD_DIR}/tflite-micro/.git" ]; then
  git clone --no-checkout https://github.com/tensorflow/tflite-micro.git "${BUILD_DIR}/tflite-micro"
fi
git -C "${BUILD_DIR}/tflite-micro" fetch --depth 1 origin "${TFLM_COMMIT}"
git -C "${BUILD_DIR}/tflite-micro" checkout --detach "${TFLM_COMMIT}"

cd "${BUILD_DIR}/tflite-micro"
make -f tensorflow/lite/micro/tools/make/Makefile \
  TARGET=linux \
  OPTIMIZED_KERNEL_DIR= \
  -j"$(nproc)" \
  microlite

TFLM_LIB="$(find gen/linux_x86_64*/lib -name 'libtensorflow-microlite.a' | head -n 1)"
TFLM_GEN_DIR="$(dirname "$(dirname "${TFLM_LIB}")")"
TFLM_SCHEMA_INC=""
SCHEMA_FOUND="$(find . -name 'schema_generated.h' | head -n 1 || true)"
if [ -n "${SCHEMA_FOUND}" ]; then
  # Strip trailing /tensorflow/lite/schema/schema_generated.h
  TFLM_SCHEMA_INC="-I${SCHEMA_FOUND%/tensorflow/lite/schema/schema_generated.h}"
fi
echo "Built TFLM library: ${TFLM_LIB} (gen=${TFLM_GEN_DIR}, schema_inc=${TFLM_SCHEMA_INC})"

g++ -std=c++17 -O2 -Wall -Wextra \
  -DTF_LITE_STATIC_MEMORY \
  -I. \
  -I"${TFLM_GEN_DIR}/genfiles" \
  ${TFLM_SCHEMA_INC} \
  -Ithird_party/flatbuffers/include \
  -Ithird_party/gemmlowp \
  -Ithird_party/ruy \
  -Ithird_party/kissfft \
  -Itensorflow/lite/micro/tools/make/downloads/flatbuffers/include \
  -Itensorflow/lite/micro/tools/make/downloads/gemmlowp \
  -Itensorflow/lite/micro/tools/make/downloads/ruy \
  -Itensorflow/lite/micro/tools/make/downloads/kissfft \
  "${SCRIPT_DIR}/main.cc" \
  "${TFLM_LIB}" \
  -lm \
  -o "${BUILD_DIR}/tflm_host_validator"

echo "Running host TFLite Micro validator against ${MODEL_PATH}"
"${BUILD_DIR}/tflm_host_validator" --model "${MODEL_PATH}" --arena-bytes "${ARENA_BYTES}"

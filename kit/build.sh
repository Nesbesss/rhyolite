#!/usr/bin/env bash
# Build Rhyolite (Qwen4-35B-A3B specialized fork of Basalt) for NVIDIA Blackwell (sm_120).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
CUDA_ARCH="${CUDA_ARCH:-120}"
MODELS="${BASALT_MODELS:-qwen4exp}"
CXX_TUNE="${CXX_TUNE:--mtune=native}"
JOBS="${JOBS:-$(nproc)}"

echo "Configuring Rhyolite in $BUILD_DIR (sm_${CUDA_ARCH}, models=${MODELS}, cxx='${CXX_TUNE}')..."
cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DBASALT_MODELS="$MODELS" \
  -DCMAKE_CXX_FLAGS="$CXX_TUNE"

echo "Building target 'basalt' with -j $JOBS..."
cmake --build "$BUILD_DIR" --target basalt -j "$JOBS"

if [ -x "$ROOT/bin/basalt" ]; then
  ln -sf basalt "$ROOT/bin/rhyolite"
  echo "Done: $ROOT/bin/rhyolite -> $ROOT/bin/basalt"
elif [ -x "$BUILD_DIR/bin/basalt" ]; then
  ln -sf basalt "$BUILD_DIR/bin/rhyolite"
  echo "Done: $BUILD_DIR/bin/rhyolite -> $BUILD_DIR/bin/basalt"
else
  echo "Build finished; check $BUILD_DIR for output binary."
fi

#!/usr/bin/env bash
# Build Rhyolite (Qwen4-35B-A3B specialized fork of Basalt) for NVIDIA Blackwell (sm_120).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { echo "Usage: $(basename "$0") [--sampler saved|502|protected]"; }
SAMPLER=saved
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --sampler) SAMPLER="${2:-}"; [ "$#" -eq 2 ] || { usage >&2; exit 2; } ;;
  *) [ "$#" -eq 0 ] || { usage >&2; exit 2; } ;;
esac
case "$SAMPLER" in
  saved) SUFFIX="" ;;
  502|protected) SUFFIX="-$SAMPLER" ;;
  *) usage >&2; exit 2 ;;
esac
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
CUDA_ARCH="${CUDA_ARCH:-120}"
MODELS="${BASALT_MODELS:-qwen4exp}"
CXX_TUNE="${CXX_TUNE:--mtune=native}"
JOBS="${JOBS:-$(nproc)}"

echo "Configuring Rhyolite in $BUILD_DIR (sm_${CUDA_ARCH}, models=${MODELS}, sampler=$SAMPLER, cxx='${CXX_TUNE}')..."
cmake -S "$ROOT" -B "$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DBASALT_MODELS="$MODELS" \
  -DRHYOLITE_SAMPLER="$SAMPLER" \
  -DCMAKE_CXX_FLAGS="$CXX_TUNE"

echo "Building target 'basalt' with -j $JOBS..."
cmake --build "$BUILD_DIR" --target basalt -j "$JOBS"

BIN="$ROOT/bin/basalt$SUFFIX"
[ -x "$BIN" ] || { echo "Missing build output $BIN" >&2; exit 1; }
ln -sf "basalt$SUFFIX" "$ROOT/bin/rhyolite$SUFFIX"
echo "Built $ROOT/bin/rhyolite$SUFFIX -> $BIN"

#!/usr/bin/env bash
# Build Rhyolite (Qwen4-35B-A3B specialized fork of Basalt) for NVIDIA Blackwell (sm_120).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
usage() { echo "Usage: $(basename "$0") [--sampler saved|protected]"; }
SAMPLER=saved
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --sampler) SAMPLER="${2:-}"; [ "$#" -eq 2 ] || { usage >&2; exit 2; } ;;
  *) [ "$#" -eq 0 ] || { usage >&2; exit 2; } ;;
esac
case "$SAMPLER" in
  saved) SUFFIX="" ;;
  protected) SUFFIX="-$SAMPLER" ;;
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

echo "Building bin/rhyolite$SUFFIX (CMake target 'basalt') with -j $JOBS..."
cmake --build "$BUILD_DIR" --target basalt -j "$JOBS"

# CMake writes bin/rhyolite[-protected] and links bin/basalt[-protected] to it, the compatibility name
BIN="$ROOT/bin/rhyolite$SUFFIX"
[ -x "$BIN" ] || { echo "Missing build output $BIN" >&2; exit 1; }
echo "Built $BIN"

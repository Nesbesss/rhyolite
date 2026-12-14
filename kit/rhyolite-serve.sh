#!/usr/bin/env bash
# Launch the saved sampler by default. The protected build has its own binary and learned profile.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${RHYOLITE_BIN:-}"
SAMPLER=saved

MODEL=""
PROFILE="${RHYOLITE_PROFILE:-}"
SEED_PROFILE="$ROOT/profiles/qwen4-35b-a3b-rtx5060ti.prof"
HOST="${RHYOLITE_HOST:-127.0.0.1}"
PORT="${RHYOLITE_PORT:-8080}"
MAX_CTX="${RHYOLITE_MAX_CTX:-524288}"
PREFILL="${RHYOLITE_PREFILL:-auto:32768}"
VRAM_RESERVE="${RHYOLITE_VRAM_RESERVE_MIB:-1250}"
RAM_MODE="${RHYOLITE_RAM_MODE:-mmap}"           # mmap (~5.0-5.4 GiB RSS) | max (--resident-budget-gib 9.5)
PLE_IN_RAM="${RHYOLITE_PLE_IN_RAM:-0}"          # 1 = --ple-io ram (+11.2 GiB RAM, requires higher memlock limit)
PLE_CACHE="${RHYOLITE_PLE_ROW_CACHE:-8388608}"  # 8M rows for IQ4_NL pack; use 4194304 for Q8_0 PLE packs
API_KEY_FILE="${RHYOLITE_API_KEY_FILE:-}"
ALIAS=""
VISION="${RHYOLITE_VISION:-dynamic}"

# Default to physical_cores - 1 workers (+ 1 host driver thread = all physical cores).
detect_phys_cores() {
  local c
  c="$(lscpu -p=CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l || true)"
  if [ -n "$c" ] && [ "$c" -ge 2 ]; then
    echo $((c - 1))
  else
    echo 5
  fi
}
POOL_WORKERS="${RHYOLITE_POOL_WORKERS:-$(detect_phys_cores)}"

usage() {
  cat <<EOF
Usage: $(basename "$0") --model PATH.rhyolite [options] [-- extra rhyolite args]

Options:
  --model PATH            Path to compact Qwen4-35B-A3B NVFP4 pack, .rhyolite or .basalt (required)
  --sampler NAME          saved (default) or protected. protected changes sampling.
  --profile PATH          Expert tier profile path (default: separate learned profile per sampler)
  --host ADDR             Bind address (default: $HOST)
  --port PORT             HTTP port (default: $PORT)
  --max-context N         Max context window (default: $MAX_CTX)
  --prefill MODE          Prefill chunk policy (default: $PREFILL; unlocks 32K chunks under --mmap-experts)
  --vram-reserve-mib N    Free VRAM reserve for desktop/display (default: $VRAM_RESERVE)
  --pool-workers N        CPU AVX2 miss-pool workers (default: auto = $POOL_WORKERS)
  --ram-mode mmap|max     mmap (~5 GiB RSS, default) or max (locks 9.5 GiB experts in RAM)
  --ple-in-ram            Keep IQ4_NL n-gram table in RAM (+11.2 GiB; eliminates SSD reads)
  --ple-row-cache N       PLE row cache entries when streaming from SSD (default: $PLE_CACHE)
  --api-key-file PATH     Enable Bearer auth using key stored in PATH
  --alias NAME            Served model alias
  --vision dynamic|off    Vision encoder mode (default: $VISION)
  -h, --help              Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --sampler) [ "$#" -ge 2 ] || { usage >&2; exit 2; }; SAMPLER="$2"; BIN=""; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --max-context) MAX_CTX="$2"; shift 2 ;;
    --prefill) PREFILL="$2"; shift 2 ;;
    --vram-reserve-mib) VRAM_RESERVE="$2"; shift 2 ;;
    --pool-workers) POOL_WORKERS="$2"; shift 2 ;;
    --ram-mode) RAM_MODE="$2"; shift 2 ;;
    --ple-in-ram) PLE_IN_RAM=1; shift ;;
    --ple-row-cache) PLE_CACHE="$2"; shift 2 ;;
    --api-key-file) API_KEY_FILE="$2"; shift 2 ;;
    --alias) ALIAS="$2"; shift 2 ;;
    --vision) VISION="$2"; shift 2 ;;
    --) shift; break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$SAMPLER" in
  saved) SUFFIX="" ;;
  protected) SUFFIX="-$SAMPLER" ;;
  *) echo "Unknown sampler $SAMPLER" >&2; usage >&2; exit 2 ;;
esac
# bin/rhyolite[-protected]; a build from before the rename has only its compatibility name, bin/basalt[-protected]
if [ -z "$BIN" ]; then
  BIN="$ROOT/bin/rhyolite$SUFFIX"
  [ -x "$BIN" ] || [ ! -x "$ROOT/bin/basalt$SUFFIX" ] || BIN="$ROOT/bin/basalt$SUFFIX"
fi
PROFILE="${PROFILE:-$ROOT/profiles/learned$SUFFIX.prof}"
[ -n "$MODEL" ] || { echo "Error: --model is required." >&2; usage >&2; exit 2; }
[ -f "$MODEL" ] || { echo "Error: model file not found: $MODEL" >&2; exit 1; }
[ -x "$BIN" ] || { echo "Missing $BIN. Run ./kit/build.sh --sampler $SAMPLER first." >&2; exit 1; }

mkdir -p "$(dirname "$PROFILE")"
if [ ! -f "$PROFILE" ] && [ -f "$SEED_PROFILE" ]; then
  cp "$SEED_PROFILE" "$PROFILE"
  echo "Seeded initial expert profile: $PROFILE"
fi

RAM_FLAGS=(--mmap-experts)
if [ "$RAM_MODE" = "max" ]; then
  RAM_FLAGS=(--resident-budget-gib 9.5)
fi

PLE_FLAGS=(--ple-row-cache "$PLE_CACHE")
if [ "$PLE_IN_RAM" = "1" ]; then
  PLE_FLAGS=(--ple-io ram)
fi

SERVE_FLAGS=(--host "$HOST" --port "$PORT")
[ -n "$API_KEY_FILE" ] && SERVE_FLAGS+=(--api-key-file "$API_KEY_FILE")
[ -n "$ALIAS" ] && set -- "$@" --alias "$ALIAS"

# Shared engine settings. The binary supplies the sampler-specific draft temperature and threshold.
EXP_FLAGS=(
  sat_boost=2
  head_pf=24
  warm_mmap=3
  async_mmap_swap=1
  async_res_up=1
  swap_yield=1
  fast_mmap_stage=1
  dflash_ple_pf=1
  adapt_on_prompt=1
  adapt_on_short=1
  seed_top=64
  seed_cont_keep=0.75
  seed_large_top=384
  seed_large_tok=256
  seed_slow_tok=64
  seed_shift_th=0.10
  nonblock_swap=1
  pipe_swap=1
  cache_v2=1
  smart_admit=1
  once_swaps=0
  slow_decay=0.998
  slow_w=0.5
  cand_slow_w=0.5
  prior_w=0.5
  cand_prior_w=0.5
  slow_admit=1.8
  cand_min=1.0
  swap_margin=0.5
  kv_rescue=1
  safe_profile_min_win=2000
  dflash_graph=1
  ple_async=1
  dflash_nvfp4=1
  dflash_cb_host=1
  dflash_cb_hot=1
  dflash_swiglu=1
  i8_vhead=1
  dflash_head_hi6=1
)
EXP_CSV="$(IFS=,; echo "${EXP_FLAGS[*]}")"

COMMAND=("$BIN" serve "$MODEL")
if nice -n -10 true 2>/dev/null; then
  COMMAND=(nice -n -10 "${COMMAND[@]}")
fi

exec "${COMMAND[@]}" \
  "${SERVE_FLAGS[@]}" \
  --max-context "$MAX_CTX" \
  --prefill "$PREFILL" \
  --kv int8 \
  --max-running 1 \
  --vision "$VISION" \
  --vram-reserve-mib "$VRAM_RESERVE" \
  --checkpoint-pool-mib 512 \
  --pool-workers "$POOL_WORKERS" \
  --prefill-cpu-share 0.45 \
  --adapt-every 1 \
  --adapt-swaps 20 \
  --adapt-decay 0.95 \
  --short-read 256 \
  "${PLE_FLAGS[@]}" \
  --exp "$EXP_CSV" \
  --conversation-cache-mib 2048 \
  --prompt-cache-root 1024 \
  --expert-profile-save "$PROFILE" \
  "${RAM_FLAGS[@]}" \
  "$@"

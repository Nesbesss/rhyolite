#!/usr/bin/env bash
# Optional opt-in installer for Rhyolite's Linux host tuning (sysctl, nice -10 limits, GPU OC service, NVMe keepawake).
# Run with sudo, e.g.:
#   sudo ./kit/install-tuning.sh --user "$USER" --sysctl --limits --keepawake /path/to/Qwen4-35B-A3B-NVFP4.basalt
#   sudo ./kit/install-tuning.sh --gpu-oc   # installs template defaulting to 0/0 offsets; edit /etc/default/rtx-blackwell-tune
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_USER="${SUDO_USER:-$USER}"
DO_SYSCTL=0
DO_LIMITS=0
DO_GPU=0
MODEL_PATH=""
LOG_PATH=""

usage() {
  cat <<EOF
Usage: sudo $(basename "$0") [options]

  --user NAME             Linux user running Rhyolite (default: $TARGET_USER)
  --sysctl                Install /etc/sysctl.d/99-rhyolite-sysctl.conf and reload sysctl
  --limits                Install /etc/security/limits.d/99-rhyolite.conf (nice -10 on next login)
  --gpu-oc                Install rtx-blackwell-tune.service (starts with safe 0/0 defaults unless configured)
  --keepawake MODEL_PATH  Install & start read-only nvme-keepawake.service targeting MODEL_PATH
  --keepawake-log PATH    Log file path for keepawake (default: /var/tmp/rhyolite-keepawake.log)
  -h, --help              Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --user) TARGET_USER="$2"; shift 2 ;;
    --sysctl) DO_SYSCTL=1; shift ;;
    --limits) DO_LIMITS=1; shift ;;
    --gpu-oc) DO_GPU=1; shift ;;
    --keepawake) MODEL_PATH="$2"; shift 2 ;;
    --keepawake-log) LOG_PATH="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[ "$(id -u)" -eq 0 ] || { echo "Please run with sudo." >&2; exit 1; }
TARGET_GROUP="$(id -gn "$TARGET_USER")"
[ -n "$LOG_PATH" ] || LOG_PATH="/var/tmp/rhyolite-keepawake.log"

if [ "$DO_SYSCTL" = 1 ]; then
  install -m 0644 "$KIT/99-rhyolite-sysctl.conf" /etc/sysctl.d/99-rhyolite-sysctl.conf
  sysctl --system >/dev/null
  echo "[ok] Installed /etc/sysctl.d/99-rhyolite-sysctl.conf"
fi

if [ "$DO_LIMITS" = 1 ]; then
  sed "s/__USER__/$TARGET_USER/g" "$KIT/99-rhyolite-limits.conf" > /etc/security/limits.d/99-rhyolite.conf
  chmod 0644 /etc/security/limits.d/99-rhyolite.conf
  echo "[ok] Installed /etc/security/limits.d/99-rhyolite.conf (applies on next login/reboot)"
fi

if [ "$DO_GPU" = 1 ]; then
  install -m 0755 "$KIT/rtx-blackwell-tune.py" /usr/local/sbin/rtx-blackwell-tune.py
  if [ ! -f /etc/default/rtx-blackwell-tune ]; then
    install -m 0644 "$KIT/rtx-blackwell-tune.env.example" /etc/default/rtx-blackwell-tune
    echo "[ok] Created /etc/default/rtx-blackwell-tune (safe 0/0 defaults — edit to set offsets)"
  else
    echo "[ok] Kept existing /etc/default/rtx-blackwell-tune"
  fi
  install -m 0644 "$KIT/rtx-blackwell-tune.service" /etc/systemd/system/rtx-blackwell-tune.service
  systemctl daemon-reload
  systemctl enable --now rtx-blackwell-tune.service
  echo "[ok] Enabled rtx-blackwell-tune.service"
fi

if [ -n "$MODEL_PATH" ]; then
  [ -f "$MODEL_PATH" ] || { echo "Model file not found: $MODEL_PATH" >&2; exit 1; }
  install -m 0755 "$KIT/nvme-keepawake.py" /usr/local/bin/nvme-keepawake.py
  sed -e "s|__USER__|$TARGET_USER|g" \
      -e "s|__GROUP__|$TARGET_GROUP|g" \
      -e "s|__MODEL_PATH__|$MODEL_PATH|g" \
      -e "s|__LOG_PATH__|$LOG_PATH|g" \
      "$KIT/nvme-keepawake.service" > /etc/systemd/system/nvme-keepawake.service
  chmod 0644 /etc/systemd/system/nvme-keepawake.service
  systemctl daemon-reload
  systemctl enable --now nvme-keepawake.service
  echo "[ok] Enabled & started nvme-keepawake.service (log: $LOG_PATH)"
fi

echo "Done. Optional GRUB hint for NVMe APST latency: see TUNING.md."

#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"
[[ -e "$SIF" ]] || { echo "Container image not found: $SIF" >&2; exit 1; }
[[ -e "$OVERLAY_TEMPLATE" || -e "$OVERLAY" ]] || {
  echo "Overlay template not found: $OVERLAY_TEMPLATE" >&2
  exit 1
}

mkdir -p "$(dirname "$OVERLAY")" "$LOG_DIR"
if [[ ! -e "$OVERLAY" ]]; then
  cp "$OVERLAY_TEMPLATE" "$OVERLAY.gz"
  gunzip "$OVERLAY.gz"
fi

cd "$SYNTHETIC_TRANSFORMER_DIR"
sbatch --account="$ACCOUNT" --partition="$CPU_PARTITION" \
  --output="$LOG_DIR/install-%j.out" hpc/install_env.sbatch

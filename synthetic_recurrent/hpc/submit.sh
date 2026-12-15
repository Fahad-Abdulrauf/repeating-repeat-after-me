#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/config.sh"
cd "$SYNTHETIC_REC_DIR"

if [[ ! -e "$OVERLAY" ]]; then
  echo "Missing Python overlay: $OVERLAY" >&2
  echo "Run bash synthetic_recurrent/hpc/setup_env.sh on the login node first." >&2
  exit 2
fi

mkdir -p "$RUN_DIR" "$LOG_DIR"
JOB_NAME=${JOB_NAME:-synthetic-recurrent}
TIME=${TIME:-12:00:00}

sbatch --account="$ACCOUNT" --partition="$GPU_PARTITION" \
  --time="$TIME" --gres=gpu:1 --cpus-per-task=8 --mem=64GB \
  --job-name="$JOB_NAME" --output="$LOG_DIR/%x-%j.out" \
  hpc/train.sbatch "$@"

#!/usr/bin/env bash
#SBATCH --job-name=synthetic-recurrent
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=USR1@180

set -euo pipefail
source "$SLURM_SUBMIT_DIR/hpc/config.sh"
mkdir -p "$RUN_DIR" "$LOG_DIR"

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1

set +e
singularity exec --nv --overlay "$OVERLAY":ro \
  --bind "$WORK_DIR" --bind "$REPO_DIR" "$SIF" \
  /bin/bash -lc 'source /ext3/env.sh; cd "$REPO_DIR"; python -m synthetic_recurrent.train "$@"' \
  bash "$@"
status=$?
set -e

if [[ $status -eq 99 && -n "${SLURM_JOB_ID:-}" ]]; then
  echo "Checkpoint saved; requeuing job ${SLURM_JOB_ID}."
  scontrol requeue "$SLURM_JOB_ID"
  exit 0
fi
exit "$status"

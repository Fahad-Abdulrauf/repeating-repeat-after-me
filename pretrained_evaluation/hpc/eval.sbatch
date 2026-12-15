#!/usr/bin/env bash
#SBATCH --job-name=pretrained-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --open-mode=append

set -euo pipefail
source "$SLURM_SUBMIT_DIR/hpc/config.sh"
mkdir -p "$RUN_DIR" "$LOG_DIR" "$HF_HOME"

echo "job=${SLURM_JOB_ID:-local} host=$(hostname) started=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv
export PYTHONUNBUFFERED=1
singularity exec --nv --overlay "$OVERLAY":ro \
  --bind "$WORK_DIR" --bind "$PRETRAINED_EVAL_DIR" "$SIF" \
  /bin/bash -lc 'source /ext3/env.sh; export HF_HOME="$HF_HOME"; cd "$PRETRAINED_EVAL_DIR"; python pretrained_exps/run_eval.py "$@"' \
  bash "$@"

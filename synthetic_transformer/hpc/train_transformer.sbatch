#!/usr/bin/env bash
#SBATCH --job-name=synthetic-transformer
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
  /bin/bash -lc 'source /ext3/env.sh; cd "$REPO_DIR"; python "$SYNTHETIC_TRANSFORMER_DIR/synthetic_exps/run_train_transformer.py" "$@"' \
  bash "$@"
status=$?
set -e

if [[ $status -eq 0 && -n "${SLURM_JOB_ID:-}" ]]; then
  output_dir=""
  args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    if [[ "${args[$i]}" == "--output_dir" && $((i + 1)) -lt ${#args[@]} ]]; then
      output_dir=${args[$((i + 1))]}
      break
    fi
  done
  if [[ -n "$output_dir" && ! -f "$output_dir/DONE" ]]; then
    echo "Checkpoint saved; requeuing job ${SLURM_JOB_ID}."
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
  fi
fi
exit "$status"

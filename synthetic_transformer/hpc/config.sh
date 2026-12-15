#!/usr/bin/env bash
# NYU paths and Slurm settings for Transformer training.

SYNTHETIC_TRANSFORMER_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
REPO_DIR=$(cd "$SYNTHETIC_TRANSFORMER_DIR/.." && pwd)
WORK_DIR=${WORK_DIR:-${SCRATCH:-/scratch/$USER}/nlp-copy}
RUN_DIR=${RUN_DIR:-$WORK_DIR/synthetic_copy/transformer/results}
LOG_DIR=${LOG_DIR:-$WORK_DIR/synthetic_copy/transformer/logs}
OVERLAY=${OVERLAY:-$WORK_DIR/env/copy-evals.ext3}
OVERLAY_TEMPLATE=${OVERLAY_TEMPLATE:-/share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz}
SIF=${SIF:-/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif}
ACCOUNT=${ACCOUNT:-ds_ga_1011-2026fa}
GPU_PARTITION=${GPU_PARTITION:-c12m85-a100-1}
CPU_PARTITION=${CPU_PARTITION:-n2c48m24}

export SYNTHETIC_TRANSFORMER_DIR REPO_DIR WORK_DIR RUN_DIR LOG_DIR OVERLAY OVERLAY_TEMPLATE SIF
export ACCOUNT GPU_PARTITION CPU_PARTITION

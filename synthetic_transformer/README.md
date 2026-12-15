# Synthetic Transformer experiments

This folder contains the from-scratch Transformer baseline, its synthetic task
helpers, and the CPU tests for tokenization, masking, scoring, and checkpoint
resume.

## Files

- `synthetic_exps/run_train_transformer.py` trains GPT-NeoX-style models with
  RoPE, NoPE, ALiBi, or Hard-ALiBi.
- `synthetic_exps/` contains the model, packing, loss, and evaluation code the
  runner imports.
- `synthetic_exps/tests/` contains the unit tests for the synthetic pipeline
  and resume behavior.
- `hpc/` submits one Transformer run to an A100 on NYU HPC.

## NYU HPC

The defaults in `hpc/config.sh` use the NYU scratch area and the
`ds_ga_1011-2026fa` account. Override `ACCOUNT`, `GPU_PARTITION`, `WORK_DIR`,
or `OVERLAY` before submission when needed. If the overlay is not set up, run
the CPU environment job once:

```bash
bash synthetic_transformer/hpc/setup_env.sh
squeue -u "$USER"
```

From the repository root, submit a copy baseline:

```bash
source synthetic_transformer/hpc/config.sh
bash synthetic_transformer/hpc/submit.sh --model T_rope --seed 1 --lr 5e-5 \
  --train_task copy --eval_task copy --min_train_len 1 --max_train_len 300 \
  --context_len 620 --epochs 15 --steps 1000 \
  --output_dir "$RUN_DIR/copy/T_rope_seed1_lr5e-5"
```

The same entry point accepts `--train_task prefix_ngram` or
`--train_task suffix_ngram` for the lookup control. Select the key size with
`--n_gram`. Use a separate output directory for every model, seed, and
learning rate. `run_train_transformer.py` saves a checkpoint and evaluation
log every `--eval_every` updates and resumes from that checkpoint when run
again with the same settings.

The seed baseline, learning-rate sweep, and prefix/suffix control can be
submitted as separate jobs with loops like these:

```bash
for seed in 1 2 3; do
  JOB_NAME="rope-seed${seed}" bash synthetic_transformer/hpc/submit.sh \
    --model T_rope --seed "$seed" --lr 5e-5 \
    --max_train_len 300 --context_len 620 --epochs 15 --steps 1000 \
    --output_dir "$RUN_DIR/copy/T_rope_seed${seed}_lr5e-5"
done

for lr in 5e-5 1e-4 5e-4; do
  JOB_NAME="rope-lr${lr}" bash synthetic_transformer/hpc/submit.sh \
    --model T_rope --seed 1 --lr "$lr" \
    --max_train_len 300 --context_len 620 --epochs 15 --steps 1000 \
    --output_dir "$RUN_DIR/copy/T_rope_seed1_lr${lr}"
done

for task in prefix_ngram suffix_ngram; do
  JOB_NAME="rope-${task}" bash synthetic_transformer/hpc/submit.sh \
    --model T_rope --seed 1 --lr 5e-5 \
    --train_task "$task" --eval_task "$task" --n_gram 3 \
    --min_train_len 6 --max_train_len 30 --context_len 420 \
    --epochs 15 --steps 1000 \
    --output_dir "$RUN_DIR/$task/T_rope_seed1"
done
```

The paper specifies epoch counts, but not optimizer updates per epoch. The
command above explicitly uses 1,000 updates per epoch; record that convention
with the result. The script's default is 2,000 updates, so pass `--steps`
explicitly for reported runs.

The job requests one A100, 8 CPUs, 64 GB RAM, and 12 hours by default. Set
`TIME=HH:MM:SS` for a different limit. Training logs are in `$LOG_DIR`; each
run directory stores its config, checkpoint, training log, evaluation log,
and final `DONE` summary.

## Unit tests

Run the CPU tests from the repository root with:

```bash
python -m pytest synthetic_transformer/synthetic_exps/tests -q
```

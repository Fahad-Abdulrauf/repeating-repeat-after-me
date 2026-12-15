# Synthetic Mamba and LSTM experiments

This folder contains the from-scratch Mamba and LSTM experiments for the
synthetic tasks in [Repeat After Me](https://arxiv.org/abs/2402.01032). It can
be copied into the project repository without the other experiment sections.

## Files

- `train.py` samples and packs examples, trains a model, evaluates it, and
  saves checkpoints and run logs.
- `data.py`, `models.py`, `lstm.py`, `loss.py`, and `metrics.py` contain the
  small pieces used by the trainer.
- `hpc/` contains the NYU paths, environment setup, job submission, and GPU
  Slurm script.

## Paper settings and run convention

The paper uses 24-layer, width-1024 Mamba models and 4-layer, width-1024 LSTMs.
It reports 15 epochs for Mamba and 300 for LSTM, with learning rates
`5e-5`, `1e-4`, and `5e-4` swept for both models. For the in-distribution
copy task, training strings have length at most 300 and the context length is
620. For length generalization, training strings have length 5–50 and the
context length is 420.

The paper does not define optimizer updates per epoch. This trainer defaults
to 1,000 updates per epoch as an explicit local convention; state that choice
when reporting a run. Each update consumes 64 packed contexts by default.
The logs separately count packed contexts and complete individual strings.
The code uses AdamW, weight decay `0.1`, 300 warmup updates, linear decay, and
gradient clipping at `1.0`. LSTM dropout defaults to `0.65` in the released
implementation; the paper does not state that value.

Each packed context joins several serialized examples, such as
`$source|answer.`. The loss mask includes the answer and its end marker; prompt
characters are present in the input but do not contribute to the loss. At
evaluation, the model receives `$source|` and generates the answer.

## NYU HPC

The defaults in `synthetic_recurrent/hpc/config.sh` use the NYU scratch area, the A100 partition,
and the `ds_ga_1011-2026fa` account. Override these in the shell before
submission if needed:

```bash
cd /path/to/repository
export ACCOUNT=ds_ga_1011-2026fa
source synthetic_recurrent/hpc/config.sh
```

The default overlay is `$WORK_DIR/env/copy-evals.ext3`. If it is not there,
prepare it and submit the CPU environment setup job:

```bash
bash synthetic_recurrent/hpc/setup_env.sh
squeue -u "$USER"
```

The setup job installs PyTorch 2.5.1 with CUDA 12.1, Mamba, and its CUDA
convolution dependency into the overlay. It does not reserve a GPU.

## Submit runs

Each command below submits one independent job. Give each run its own output
directory. The trainer resumes from `checkpoint.pt` in that directory by
default.

In-distribution copy, Mamba S32, seed 1:

```bash
bash synthetic_recurrent/hpc/submit.sh --task copy --model mamba --seed 1 \
  --state_dim 32 --lr 1e-4 --min_train_len 1 --max_train_len 300 \
  --context_len 620 --epochs 15 --steps_per_epoch 1000 \
  --output_dir "$RUN_DIR/s1/mamba_s32_seed1_lr1e-4"
```

In-distribution copy, LSTM, seed 1:

```bash
bash synthetic_recurrent/hpc/submit.sh --task copy --model lstm --seed 1 \
  --lr 5e-5 --min_train_len 1 --max_train_len 300 \
  --context_len 620 --epochs 300 --steps_per_epoch 1000 \
  --output_dir "$RUN_DIR/s1/lstm_seed1_lr5e-5"
```

Length generalization (S2) uses strings of length 5–50 for training. The
evaluation command below measures lengths 37, 50, 100, 200, 500, and 1,000:

```bash
bash synthetic_recurrent/hpc/submit.sh --task copy --model mamba --seed 1 \
  --state_dim 32 --lr 1e-4 --min_train_len 5 --max_train_len 50 \
  --context_len 420 --epochs 15 --steps_per_epoch 1000 \
  --eval_lengths 37,50,100,200,500,1000 --stop_on_perfect \
  --output_dir "$RUN_DIR/s2/mamba_s32_seed1_lr1e-4"
```

Use `--model lstm --epochs 300` for the LSTM run. For the retrieval tasks,
submit the same command with `--task suffix_ngram` for S4 or
`--task prefix_ngram` for S5. Set `--max_train_len`, `--context_len`, and
`--eval_lengths` as required by the experiment being run.

The repository's S4/S5 settings use maximum training length 30, context 420,
3-character keys, and evaluation lengths 10, 30, 50, 70, and 100. For example:

```bash
bash synthetic_recurrent/hpc/submit.sh --task suffix_ngram --model mamba --seed 1 \
  --state_dim 32 --min_train_len 5 --max_train_len 30 --n_gram 3 \
  --context_len 420 --eval_lengths 10,30,50,70,100 \
  --epochs 15 --steps_per_epoch 1000 \
  --output_dir "$RUN_DIR/s4/mamba_s32_seed1"
```

Use `--task prefix_ngram` and an `s5/` output directory for S5. For an LSTM,
use `--model lstm --epochs 300`; its layer count defaults to four.

The default request is one A100, 8 CPUs, 64 GB RAM, and 12 hours. Change the
wall time for one submission with `TIME=HH:MM:SS`, for example:

```bash
TIME=01:00:00 bash synthetic_recurrent/hpc/submit.sh --task copy --model mamba --seed 1 \
  --state_dim 32 --max_train_len 300 --context_len 620 \
  --epochs 15 --steps_per_epoch 1000 \
  --output_dir "$RUN_DIR/s1/mamba_s32_seed1_short"
```

The Slurm job saves a checkpoint every 200 updates and checkpoints on the
pre-timeout signal. Slurm requeues that job. Check a job and its output with:

```bash
squeue -u "$USER"
tail -f "$LOG_DIR/<job-name>-<job-id>.out"
cat "$RUN_DIR/s1/mamba_s32_seed1_lr1e-4/DONE.json"
```

If a job exits or is cancelled, submit the same command again with the same
output directory to resume. Keep the training arguments the same when
resuming.

## Outputs

Each run directory contains:

- `config.json`: arguments and model size.
- `train_steps.jsonl`: loss, learning rate, and example/context counts by update.
- `epochs.csv`: per-epoch totals and training time.
- `evaluation.csv`: evaluation metrics and example count.
- `checkpoint.pt`: model, optimizer, scheduler, and random-number states.
- `DONE.json`: final run summary, written when training finishes.

Slurm output goes to `$LOG_DIR/<job-name>-<job-id>.out`. Both paths are under
`$WORK_DIR`, outside the Git checkout.

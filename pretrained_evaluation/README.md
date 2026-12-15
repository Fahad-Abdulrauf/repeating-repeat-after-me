# Pretrained-model evaluations

This folder contains the pretrained-model evaluation code for *Repeat After Me*.
It covers phone-book lookup, C4 copying, and SQuAD, plus character-level scores
and phone-book prompt variants.

## Files

- `pretrained_exps/run_eval.py` runs one model and task.
- The other Python files in `pretrained_exps/` build prompts, load models, and
  calculate metrics.
- `pretrained_exps/dir_counter_lengths/squad/dictionary_squad.json` contains
  the bundled SQuAD examples used by the evaluation.
- `hpc/` submits one GPU evaluation at a time on NYU HPC.

## NYU HPC

The defaults in `hpc/config.sh` use `$WORK_DIR/hf_cache` for model downloads,
put results outside the checkout, and request one A100, 8 CPUs, and 64 GB RAM.
The default account is `ds_ga_1011-2026fa`; set `ACCOUNT` before submitting to
use another account. If the configured overlay is not installed yet, prepare
it and submit a CPU-only environment job:

```bash
bash pretrained_evaluation/hpc/setup_env.sh
squeue -u "$USER"
```

From the repository root:

```bash
source pretrained_evaluation/hpc/config.sh
bash pretrained_evaluation/hpc/submit.sh --model state-spaces/mamba-370m \
  --task phone_book --variant standard --lengths 20 60 100 \
  --seed 1 --results_root "$RUN_DIR" --run mamba370m_seed1
```

For Pythia, use a model name such as `EleutherAI/pythia-1.4b`. Other tasks are
`c4_copy` and `squad`; phone-book prompt formats are selected with `--variant`.
Each command submits a separate Slurm job. Set a different `JOB_NAME` if you
submit several jobs together. Use a distinct `--run` for each model, seed, and
prompt variant. Set `TIME=HH:MM:SS` to change the time limit.

The evaluation writes a `config.json`, one `examples.jsonl` record per prompt,
and `summary.csv`/`summary.json` under `$RUN_DIR/<task>/<run-name>/`. The
example file is flushed after each prediction. Re-submit the same command to
continue an interrupted run; completed examples are skipped. Slurm logs are in
`$LOG_DIR`.

## Evaluation setup

Phone-book jobs use 3 batches of 32 examples by default. The model and task
options, including the extra prompt variants, are recorded in each run's
`config.json`. The same seeds give the models matching prompts. C4 uses the
configured Hugging Face cache and downloads the dataset if it is not available
locally.

The paper's code and this evaluation pipeline differ in some implementation
details. Use each run's saved configuration when describing precision, prompt
variant, data source, and example count.

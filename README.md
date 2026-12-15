# Repeat After Me reproduction

Code for the group's reproduction experiments based on [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032).

## Experiment folders

- `synthetic_recurrent/` — from-scratch Mamba and LSTM tasks.
- `synthetic_transformer/` — from-scratch Transformer tasks and pipeline tests.
- `pretrained_evaluation/` — pretrained-model evaluations and prompt/metric extensions.

Each folder has its own README and NYU HPC Slurm scripts. Training outputs, checkpoints, model caches, and Slurm logs are configured to live under scratch, outside the repository. The synthetic trainers expose optimizer updates per epoch as an explicit run setting; the paper reports epochs but does not define updates per epoch.

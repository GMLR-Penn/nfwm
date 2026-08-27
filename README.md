# NFWM

NFWM is a visual latent world model with an invertible autoregressive patch-flow
encoder, Gaussian register tokens, action-conditioned latent dynamics, and a
register-only inverse-dynamics auxiliary objective. This repository contains one
canonical model implementation shared by PushT, Cube, Reacher, TwoRoom, LIBERO,
and stochastic Teleport TwoRoom.

## Model

An image is resized to `96 x 96` and split into `144` non-overlapping `8 x 8`
RGB patches. Eight Gaussian register tokens are appended before four
autoregressive flow blocks transform the `152 x 192` token tensor:

```text
image -> patchify -> append 8 Gaussian registers -> invertible patch flow -> u_t
u_{<=t}, action_{<=t} -> action-conditioned Transformer -> mu, sigma -> u_{t+1}
registers(u_{t+1}) - registers(u_t) -> LayerNorm -> inverse-dynamics MLP
```

The default predictor uses six Transformer blocks, 16 attention heads, learned
absolute patch/time positions, AdaLN action conditioning, and a context window
of up to three frames. Rollout samples `u = mu + sigma * epsilon`. Standard tasks
fix `sigma=1`; the stochastic Teleport V5 exact-goal preset learns it.

The training objective is

```text
L = L_prior_nll + L_logdet + 0.1 L_inverse
```

with per-dimension likelihood reduction. The flow uses `soft_clip=4`, softplus
scale, `sigma_min=0.1`, matched train/validation image noise, and no latent-norm
penalty. Inverse dynamics always uses a ground-truth adjacent latent pair and
only reads the eight register tokens.

## Layout

```text
NFWM/
  nfwm/
    nfwm.py                 model and CEM cost
    module.py               action encoder
    train.py                training objective and entry point
    eval.py                 multi-task CEM evaluation
    eval_libero.py          LIBERO intermediate-goal CEM evaluation
    teleport_env.py         stochastic TwoRoom environment
    config/train/           model and six dataset presets
  launch/
    train_nfwm.sh
    eval_cem_300_30_30.sh
    eval_libero_cem_300_30_30.sh
```

Datasets, checkpoints, W&B state, videos, plots, and runtime caches are not
tracked by git.

## Environment

The base dependencies are listed in `nfwm/requirements.txt`, and the exact
development snapshot is recorded in `nfwm/requirements_frozen.txt`. Training
and the four Stable World Model tasks use the `jepa-wms` conda environment.
LIBERO evaluation additionally needs a LIBERO virtual environment; point
`LIBERO_ENV` at its root.

Runtime output defaults to `/scratch/tmp/$USER/NFWM/runtime`. Override it with
`NFWM_RUNTIME_ROOT`. Prepared datasets can already live under
`$LOCAL_DATASET_DIR/datasets`, or be linked for one launch with `DATASET_H5`.

## Training

Use the same launcher for all six datasets:

```bash
TASK=pusht DATASET_H5=/path/to/pusht_expert_train.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh

TASK=cube DATASET_H5=/path/to/cube_single_expert.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh

TASK=reacher DATASET_H5=/path/to/reacher.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh

TASK=tworoom DATASET_H5=/path/to/tworoom.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh

TASK=libero DATASET_H5=/path/to/libero_90_all_7d.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh

TASK=teleport DATASET_H5=/path/to/tworoom_teleport_v5_exact_train.h5 \
  sbatch /home/lizijia/NFWM/launch/train_nfwm.sh
```

Any Hydra option can be appended to the command. Common shell overrides include
`MAX_EPOCHS`, `BATCH_SIZE`, `NUM_WORKERS`, `INPUT_NOISE_STD`,
`REGISTER_NOISE_STD`, `INVERSE_WEIGHT`, `INVERSE_TARGET`, and
`FIXED_PRIOR_SIGMA`.

## Evaluation

The standard evaluator uses CEM `300/30/30`, model sampling, matched input and
register corruption, and all-token latent MSE by default:

```bash
TASK=pusht RUN_ID=nfwm_run EPOCHS=all \
  sbatch /home/lizijia/NFWM/launch/eval_cem_300_30_30.sh
```

`TASK` can be `pusht`, `cube`, `reacher`, `tworoom`, or `teleport`. Set
`COST_MODE` to `all_tokens`, `patches_only`, or `registers_only`; set
`ROLLOUT_MODE=mu` for a deterministic diagnostic. Teleport defaults to the
compact V5 exact-goal data with `frameskip=5`, a five-step latent horizon, and a
25-environment-step open-loop budget. It accepts a fixed paired manifest through
`EVAL_ROWS_FILE`.

LIBERO uses its fixed-state intermediate-goal evaluator and writes both
environment and imagination videos:

```bash
CHECKPOINT=/path/to/weights_epoch_30.pt \
MANIFEST=/path/to/intermediate_goal_manifest.json \
ACTION_STATS_H5=/path/to/libero_90_all_7d.h5 \
LIBERO_ENV=/path/to/libero-jepa-wms \
  sbatch /home/lizijia/NFWM/launch/eval_libero_cem_300_30_30.sh
```

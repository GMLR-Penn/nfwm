# NFWM

NFWM is a normalizing-flow world model for PushT planning. The encoder is an
invertible patch flow, the predictor learns next-step dynamics in the full patch
latent tensor, and CEM evaluates action candidates with the learned latent cost.

## Layout

```text
NFWM/
  nfwm/
    nfwm.py
    module.py
    train.py
    eval.py
    utils.py
    config/
      train/nfwm.yaml
      train/model/nfwm.yaml
      train/data/pusht.yaml
      eval/pusht_nfwm.yaml
      eval/solver/cem.yaml
  launch/
    train_stable.sh
    train_inverse_dynamics.sh
    train_inverse_dynamics_agg_ts.sh
    eval_cem_300_30_30.sh
```

The repository tracks only the clean NFWM path. Local datasets, checkpoints,
logs, W&B files, legacy scripts, and comparison worktrees are ignored.

## Model Variants

All variants use the same stable flow settings:

```text
soft_clip = 4.0
use_softplus_scale = true
sigma_min = 0.1
noise_std = 0.03
val_noise = true
per_dim_mean = true
logdet_weight = 0.1
fixed_prior_sigma_eq_1 = true
latent_norm_weight = 1e-4
```

The three kept training variants are:

```text
stable
stable + GT inverse dynamics
stable + GT inverse dynamics + agg temporal straightening
```

The inverse dynamics auxiliary loss uses the ground-truth next latent
`u_{t+1}`, reads out a LayerNormed flattened latent delta, and predicts the
detached encoded action.

## Training

```bash
sbatch /home/lizijia/NFWM/launch/train_stable.sh
sbatch /home/lizijia/NFWM/launch/train_inverse_dynamics.sh
sbatch /home/lizijia/NFWM/launch/train_inverse_dynamics_agg_ts.sh
```

The scripts read and write under `/home/lizijia/NFWM/.cache/stable-wm`. If the
PushT HDF5 files are not already in that cache, provide source paths once:

```bash
PUSHT_TRAIN_H5=/path/to/pusht_expert_train.h5 \
PUSHT_VAL_H5=/path/to/pusht_expert_val.h5 \
sbatch /home/lizijia/NFWM/launch/train_stable.sh
```

## CEM Evaluation

The CEM launch script is fixed to `300/30/30` candidates/steps/top-k.

```bash
POLICIES="run_id/weights_epoch_31.pt,run_id/weights_epoch_50.pt" \
sbatch /home/lizijia/NFWM/launch/eval_cem_300_30_30.sh
```

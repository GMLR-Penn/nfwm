# NFWM

NFWM is a visual latent world model with an invertible autoregressive patch-flow
encoder, Gaussian register tokens, action-conditioned latent dynamics, and a
register-only inverse-dynamics auxiliary objective. An optional query-reader
variant keeps the flow register-free and reads its patch latents with a separate
auxiliary Transformer. Both variants share the training and evaluation code for
PushT, Cube, Reacher, TwoRoom, LIBERO,
stochastic Teleport TwoRoom, and ordinary/stochastic Atari Boxing.

## Model

An image is resized to `96 x 96` and split into `144` non-overlapping `8 x 8`
RGB patches. Eight Gaussian register tokens are appended before four
autoregressive flow blocks transform the `152 x 192` token tensor:

```text
image -> patchify -> append 8 Gaussian registers -> invertible patch flow -> u_t
u_{<=t}, action_{<=t} -> action-conditioned Transformer -> mu, sigma -> u_{t+1}
LayerNorm(flatten(registers(u_{t+1}))) - LayerNorm(flatten(registers(u_t))) -> inverse-dynamics MLP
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

### Query-reader architecture

Select `MODEL_CONFIG=query_reader` in the training launcher, or
`model=query_reader` with Hydra. The existing Gaussian-register model remains
the default for backward compatibility.

```text
image -> patchify -> invertible patch flow -> u_t (144 x 192)
u_{<=t}, action_{<=t} -> unchanged predictor -> mu, sigma -> u_{t+1}

u_t + learned slot positions -> append 8 learned queries
    -> 2 full self-attention blocks -> take query outputs -> flatten -> LayerNorm -> q_t
q_{t+1} - q_t -> inverse-dynamics MLP -> encoded action
```

The reader has three attention heads of width 64 and an MLP width of 768.
Its eight query tokens and all patch tokens interact bidirectionally within each
frame. This is a small self-attention reader, not a cross-attention-only
Perceiver. The flattened readout has width 1536 and the inverse head has hidden
width 128. Each frame is normalized before taking the difference.

Inverse dynamics uses GT adjacent frames and a detached encoded-action target.
The reader input is **not** detached: its auxiliary gradient reaches the flow.
The learned queries are not Gaussian augmentation variables, are not part of the
flow state, and are neither predicted nor sampled during rollout. The predictor
and NF likelihood operate only on the original patch latents. CEM scores all
144 patch tokens; `all_tokens` and `patches_only` are identical for this variant,
and `registers_only` is unavailable. The reader is not called during planning.

Image corruption, NF loss weights, data handling, action conditioning, context
length, checkpoint saving, and rollout visualization use the shared code path.
For example, to select the learned-sigma query-reader variant explicitly:

```bash
TASK=tworoom MODEL_CONFIG=query_reader FIXED_PRIOR_SIGMA=false \
DATASET_H5=/path/to/tworoom.h5 bash launch/train_nfwm.sh
```

This architecture switch does not change dataset splits or other task presets.
Checkpoint loading selects the architecture from the saved `config.yaml` and
loads the state dictionary strictly. When using the model API directly,
`model.rollout_final_mean = True` uses the last prediction's mean while keeping
earlier rollout steps sampled; the default remains sampling at every step.

The Boxing preset embeds categorical Atari actions, trains inverse dynamics with
cross entropy, and supports detached encoder and predictor reward/termination
probes trained for 50 epochs after the world model is frozen. Its episode-safe
HDF5 loader keeps clips within episode boundaries and provides both natural and
termination-focused validation streams.

## Layout

```text
NFWM/
  nfwm/
    nfwm.py                 model and CEM cost
    nfwm_query_reader.py    register-free model with auxiliary query reader
    module.py               action encoder
    boxing_data.py          Atari Boxing dataset and validation adapters
    train.py                training objective and entry point
    eval.py                 multi-task CEM evaluation
    eval_libero.py          LIBERO intermediate-goal CEM evaluation
    teleport_env.py         stochastic TwoRoom environment
    config/train/           model and seven dataset presets
  launch/
    train_nfwm.sh
    eval_cem_300_30_30.sh
    eval_libero_cem_300_30_30.sh
    train_boxing.sh          portable NFWM / LeWM / SMWM WM training
  actor_critic/
    latent_actor_critic.py   independent attention actor and value network
    train_boxing_actor_critic.py
    evaluate_boxing_closed_loop.py
    evaluate_and_select.py
  models/
    lewm/                    LeWM Boxing training snapshot and MIT license
    smwm/                    SMWM Boxing training snapshot and MIT license
  boxing/
    train_frozen_dual_reward_heads.py
    frozen_dual_reward_heads.py
    stochastic_boxing_dataset.json
    export_checkpoint_bundle.py
    envs/                   ordinary/noisy-opponent evaluation runtime
    train_state_reward_head.py
    evaluate_action_ranking.py
    state_reward_head.py
```

Datasets, checkpoints, W&B state, videos, plots, and runtime caches are not
tracked by git.

## Environment

The base dependencies are listed in `nfwm/requirements.txt`, and the exact
development snapshot is recorded in `nfwm/requirements_frozen.txt` for reference,
not as the fresh-install requirements. Use an activated environment with the
listed dependencies; no particular conda environment name is required.
LIBERO evaluation additionally needs a LIBERO virtual environment; point
`LIBERO_ENV` at its root.

The repository includes latent actor--critic policy training and real-environment
Boxing evaluation. PPO data collection and dataset-generation pipelines are not
included.
Large HDF5 datasets, model checkpoints, videos, and generated artifacts are
intentionally excluded from git.

Portable launchers use the active Python environment; explicit conda activation
is optional through `CONDA_ENV` and `CONDA_ROOT`. For the complete Boxing stack,
install `python -m pip install -r requirements-boxing.txt` in a dedicated Python
3.10 environment. Checkpoint files are not required to train from scratch.

Runtime output defaults to the repository-local `runtime/`. Override it with
`NFWM_RUNTIME_ROOT`. Prepared datasets can already live under
`$LOCAL_DATASET_DIR/datasets`, or be linked for one launch with `DATASET_H5`.

## Datasets

All datasets used in this repository are available on
[Hugging Face: PeterLiZijia/nfwm](https://huggingface.co/datasets/PeterLiZijia/nfwm).
Download the prepared HDF5 files and supply their local paths to the training
commands below.

## Training

Use the same launcher for all supported tasks:

```bash
TASK=pusht DATASET_H5=/path/to/pusht_expert_train.h5 \
  bash launch/train_nfwm.sh

TASK=cube DATASET_H5=/path/to/cube_single_expert.h5 \
  bash launch/train_nfwm.sh

TASK=reacher DATASET_H5=/path/to/reacher.h5 \
  bash launch/train_nfwm.sh

TASK=tworoom DATASET_H5=/path/to/tworoom.h5 \
  bash launch/train_nfwm.sh

TASK=libero DATASET_H5=/path/to/libero_90_all_7d.h5 \
  bash launch/train_nfwm.sh

TASK=teleport DATASET_H5=/path/to/tworoom_teleport_v5_exactgoal_train.h5 \
  bash launch/train_nfwm.sh

TASK=boxing \
TRAIN_DATASET_H5=/path/to/boxing_train.h5 \
VALIDATION_DATASET_H5=/path/to/boxing_test.h5 \
  bash launch/train_nfwm.sh
```

Any Hydra option can be appended to the command. Common shell overrides include
`MAX_EPOCHS`, `BATCH_SIZE`, `NUM_WORKERS`, `INPUT_NOISE_STD`,
`REGISTER_NOISE_STD`, `INVERSE_WEIGHT`, `INVERSE_TARGET`, and
`FIXED_PRIOR_SIGMA`.

For the complete NFWM, LeWM, and SMWM workflow—world-model training, both
post-hoc reward heads, independent actor--critic policies with BC + KL, DEV
checkpoint selection, and real closed-loop evaluation—see
[`boxing/README.md`](boxing/README.md). It also documents supplied-benchmark
open-loop action ranking as a separate evaluation protocol.

## Checkpoints

Pretrained checkpoint downloads are not published yet. Training code is available
now. For future Boxing releases, `boxing/export_checkpoint_bundle.py` packages
WM weights, architecture configuration, both frozen reward heads, and the two
trained policies with portable paths and checksums. Once downloaded, evaluate
with `actor_critic/evaluate_boxing_closed_loop.py --bundle ... --reward-head
encoder` (or `predictor`); no training dataset or data-collection code is needed.
See the [release and evaluation commands](boxing/README.md#portable-checkpoint-releases).

## Evaluation

The standard evaluator uses CEM `300/30/30`, model sampling, matched input and
register corruption, and all-token latent MSE by default:

```bash
TASK=pusht RUN_ID=nfwm_run EPOCHS=all \
  bash launch/eval_cem_300_30_30.sh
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
  bash launch/eval_libero_cem_300_30_30.sh
```

The launch scripts can also run under Slurm. Set `NFWM_ROOT` to the actual
checkout directory when submitting with `sbatch` (Slurm relocates the script),
and pass your cluster-specific partition/QoS/resource options at submission.

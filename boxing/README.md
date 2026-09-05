# Boxing Training and Evaluation

This directory provides a supplied-data workflow for NFWM, LeWM, and SMWM on
ordinary and stochastic Atari Boxing. The same model implementations and
episode-safe loaders support both datasets. Policy training, environment
wrappers, collection, and splitting are outside this repository.

## Published datasets

Prepared datasets are available at
[PeterLiZijia/nfwm on Hugging Face](https://huggingface.co/datasets/PeterLiZijia/nfwm).
The stochastic Boxing release is pinned in
[stochastic_boxing_dataset.json](stochastic_boxing_dataset.json), including its
Hub revision, sizes, and SHA-256 hashes.

| Dataset | Hub directory | Train transitions / episodes | Test transitions / episodes |
| --- | --- | --- | --- |
| Ordinary Boxing | `datasets/boxing/` | 904,014 / 751 | 101,287 / 84 |
| Stochastic Boxing | `datasets/boxing/stochastic_rom_cpu_noise025/` | 904,569 / 799 | 99,179 / 88 |

Stochastic Boxing uses a live two-player environment against the ROM computer
opponent with per-emulator-frame Player-2 action noise of 0.25. Both datasets
use RGB observations resized to 96 x 96, 18 discrete Player-1 actions, frame
skip 5, and sticky actions disabled. Train/test files are physically
materialized, episode-disjoint splits. Only Player-1 observations and actions
condition the world model; opponent audit arrays are not model inputs.

Download just the supplied stochastic files with the Hugging Face CLI:

```bash
export DATA_ROOT=/absolute/path/to/data
hf download PeterLiZijia/nfwm --repo-type dataset \
  --revision a9f1b844aa63b71d1d542081d32b9b807b80b25d \
  --include "datasets/boxing/stochastic_rom_cpu_noise025/*" \
  --local-dir "$DATA_ROOT"

export DATA_DIR="$DATA_ROOT/datasets/boxing/stochastic_rom_cpu_noise025"
(cd "$DATA_DIR" && sha256sum -c SHA256SUMS)
export TRAIN_H5="$DATA_DIR/boxing_rom_cpu_noise025_rgb96_seed1_train.h5"
export VAL_H5="$DATA_DIR/boxing_rom_cpu_noise025_rgb96_seed1_test.h5"
export MODEL_TAG=boxing_stochastic
```

For ordinary Boxing, point `TRAIN_H5` and `VAL_H5` to
`boxing_rgb96_seed1_train.h5` and `boxing_rgb96_seed1_test.h5`, and set
`MODEL_TAG=boxing`. The training commands below are otherwise identical.
Dataset files and checkpoints are stored outside git.

## Data contract

Each HDF5 file contains an `episodes` group with:

```text
observations  uint8   (transitions + 1, 96, 96, 3)
actions       integer (transitions,) with values in [0, 17]
rewards       numeric (transitions,)
terminated    bool    (transitions,)
truncated     bool    (transitions,)
```

The root attributes are `schema_version="boxing-rgb-episodes-v1"`,
`frameskip=5`, and `split="train"` or `split="test"`.
Clips stay within episodes. The termination target uses only `terminated[t]`;
`truncated[t]` marks an episode boundary without being a positive termination
target. Stochastic episodes also carry `rom_teacher_micro_actions[T,5]`,
`executed_opponent_micro_actions[T,5]`, `opponent_noise_mask[T,5]`, and
`emulator_frames[T]` for audit.

Set runtime locations before training:

```bash
export RUNS_ROOT=/absolute/path/to/runs
export NFWM_RUNTIME_ROOT="$RUNS_ROOT/nfwm_runtime"
export STABLEWM_HOME="$RUNS_ROOT/stablewm"
export WANDB_DIR="$RUNS_ROOT/wandb"
mkdir -p "$RUNS_ROOT" "$NFWM_RUNTIME_ROOT" "$STABLEWM_HOME" "$WANDB_DIR"
```

## Stage 1: world-model training

The Boxing presets train the world model for 50 epochs with batch size 128,
history size 3, one GPU, and bfloat16 precision. Reward/termination loss
weights default to zero during this stage. The head modules are retained for
checkpoint compatibility; their supervised training happens only in stage 2.
NFWM's flow, predictor, Gaussian sampling, and inverse-dynamics architecture
are unchanged.

Run these commands from the repository root, one model per process:

```bash
(
  cd nfwm
  python train.py --config-name=nfwm data=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir="nfwm_$MODEL_TAG" output_model_name="nfwm_$MODEL_TAG"
)

(
  cd models/lewm
  python train.py --config-name=lewm data=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir="lewm_$MODEL_TAG" output_model_name="lewm_$MODEL_TAG"
)

(
  cd models/smwm
  python train.py --config-path=config/train --config-name=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir="smwm_$MODEL_TAG" output_model_name="smwm_$MODEL_TAG"
)
```

The existing NFWM Slurm launcher also accepts stochastic data through
`TASK=boxing`, `TRAIN_DATASET_H5`, and `VALIDATION_DATASET_H5`.
Hydra overrides may be appended to any command. W&B behavior remains controlled
by each model's `wandb.enabled` and `wandb.config`.

## Stage 2: both heads on the frozen final checkpoint

Both probes are implemented in the model and trained together by
`train_frozen_dual_reward_heads.py`:

| Head | Input | Targets |
| --- | --- | --- |
| Encoder | Current encoder latent `z[t]` only | `reward[t], terminated[t]` |
| Predictor | Final predictor hidden state at `t`, conditioned on latent/action history | `reward[t], terminated[t]` |

The encoder head accepts neither `action[t]` nor `z[t+1]`. For NFWM, the
existing token-wise MLP and mean of scalar token predictions are retained.
LEWM and SMWM use their vector-latent probe. Both probe inputs are detached.
The encoder, action encoder, predictor backbone, projectors, and other
world-model parameters stay frozen in eval mode. Only the two probes belong
to the optimizer.

Use the final world-model checkpoint and the original train/test split:

```bash
python boxing/train_frozen_dual_reward_heads.py \
  --model nfwm \
  --world-model-checkpoint /absolute/path/to/weights_epoch_50.pt \
  --train-dataset "$TRAIN_H5" --val-dataset "$VAL_H5" \
  --output-dir "$RUNS_ROOT/nfwm_$MODEL_TAG/reward_heads" \
  --device cuda:0 --epochs 50 --batch-size 128
```

Repeat with `--model lewm` and `--model smwm` and their own final checkpoints.
NFWM/LEWM checkpoints need the saved adjacent `config.yaml`; SMWM's
`checkpoints/last.ckpt` needs the saved `config.yaml` in its parent run directory.

Each head run makes 50 full passes over the training clips and records both
natural and termination-focused validation. It saves a single **head-only**
checkpoint containing separate `encoder_head_state_dict` and
`predictor_head_state_dict`, plus the source world-model SHA-256. Outputs are
`checkpoints/last.pt`, `checkpoints/best.pt`, per-epoch checkpoints, metrics,
and a `COMPLETE` marker. The source world-model checkpoint is never overwritten.
Use `--resume` to continue the head run. For the fixed 50-epoch protocol,
use `checkpoints/last.pt` downstream.

The older `train_state_reward_head.py` remains a separate, optional encoder-only
probe trainer with an update budget. It also uses `z[t] -> reward[t]` and
natural termination only. Its checkpoint format differs from the combined
two-head format; it is not the default 50-epoch protocol.

## Supplied-benchmark evaluation

The existing evaluator consumes a prepared HDF5 benchmark with
`schema_version="boxing-counterfactual-action-ranking-v1"`. Candidate action
sequences are rolled out open-loop and ranked by summed predicted rewards.
It does not launch an Atari environment. Use a benchmark generated for the
same environment as the world model; the ordinary Boxing action-ranking
benchmarks on the Hub do not represent the noisy-opponent environment.

Overlay the separately trained two-head checkpoint and choose either probe:

```bash
python boxing/evaluate_action_ranking.py \
  --model nfwm --checkpoint /absolute/path/to/weights_epoch_50.pt \
  --dataset /absolute/path/to/matching_boxing_action_ranking.h5 \
  --auxiliary-head-checkpoint "$RUNS_ROOT/nfwm_$MODEL_TAG/reward_heads/checkpoints/last.pt" \
  --reward-head predictor \
  --output-dir "$RUNS_ROOT/evaluation/nfwm_predictor" --device cuda:0
```

Use `--reward-head encoder` and a different output directory to evaluate the
other head from the same checkpoint. The encoder scores `z[0], ..., z[H-1]`
for rewards `r[0], ..., r[H-1]`. Loading verifies both the model name and the
world-model SHA-256. Use `lewm` or `smwm` with matching model/head checkpoints
for the other models.

Legacy external encoder-only checkpoints use `--reward-head state` with
`--state-head-checkpoint`. Old checkpoints trained on `z[t+1]` must be
retrained before current-state evaluation.

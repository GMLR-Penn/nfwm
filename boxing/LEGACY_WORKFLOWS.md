# Legacy Boxing Training and Evaluation

These retained ordinary/dual-head interfaces document historical experiments,
not the current stochastic Boxing protocol. For the predictor-only workflow,
use [stochastic/README.md](stochastic/README.md). The current workflow does not
train encoder reward heads or apply ongoing BC loss during imagination RL.

This directory provides a supplied-data workflow for NFWM, LeWM, and SMWM on
ordinary and stochastic Atari Boxing. The same model implementations and
episode-safe loaders support both datasets. The repository includes world-model
training, frozen dual reward-head training, latent actor--critic training, and
real-environment closed-loop evaluation. PPO/data collection and splitting are
not included. Download the already prepared datasets from Hugging Face.

## Installation

Use Python 3.10 in a dedicated environment and run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-boxing.txt
```

CUDA is recommended for training. `--device cpu` is supported by reward-head
training, actor--critic training and policy evaluation, but can be slow.
`ale-py==0.11.2` runs ordinary Boxing; `multi-agent-ale-py==0.1.12` runs the
stochastic environment. PettingZoo itself is not required. The stochastic
runtime validates the Boxing ROM SHA-256 before starting. ROM files are not
distributed in this repository; it resolves an installed ALE Boxing ROM or
accepts `--rom-opponent-rom-path /path/to/boxing.bin`.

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

The portable launcher supplies runtime paths and disables W&B by default:

```bash
MODEL=nfwm TRAIN_H5="$TRAIN_H5" VAL_H5="$VAL_H5" RUNS_ROOT="$RUNS_ROOT" \
  bash launch/train_boxing.sh
```

Repeat with `MODEL=lewm` and `MODEL=smwm`. `MAX_EPOCHS` defaults to 50;
additional Hydra overrides may follow the launcher command. Direct equivalents:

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

## Stage 3: train both latent actor--critic policies

Use the same training HDF5 file as stage 1, with the final WM checkpoint and
the stage-2 head checkpoint. One independently optimized policy is required for
each reward head. No real-environment interaction happens during this training.

```bash
export MODEL=nfwm                         # or lewm / smwm
export WM_CHECKPOINT=/path/to/final_world_model.pt
export HEAD_CHECKPOINT=/path/to/reward_heads/checkpoints/last.pt
export POLICY_ROOT="$RUNS_ROOT/${MODEL}_policies"

for HEAD in encoder predictor; do
  python actor_critic/train_boxing_actor_critic.py \
    --model "$MODEL" --checkpoint "$WM_CHECKPOINT" \
    --auxiliary-head-checkpoint "$HEAD_CHECKPOINT" --reward-head "$HEAD" \
    --dataset "$TRAIN_H5" --output-dir "$POLICY_ROOT/$HEAD" \
    --updates 2000 --batch-size 32 --horizon 20 --context-size 3 \
    --behavior-cloning-coefficient 0.5 --action-prior-kl-coefficient 0.1 \
    --entropy-coefficient 0.001 --device cuda
done
```

The default actor objective combines imagined REINFORCE, entropy, real-data BC
and empirical action-prior KL, with a critic smooth-L1 lambda-return objective:

```text
L = L_policy(entropy coefficient 0.001)
    + 0.5 L_value + 0.5 L_BC + 0.1 KL(pi || training-action-frequency)
```

Advantages use the original per-update z-score normalization. Learning rate is
1e-4, gamma 0.985, lambda 0.95. All WM/head inference is detached; only the
independent actor--critic belongs to the optimizer. Encoder reward uses the
current `z[t]` before dynamics; predictor reward uses the predictor's final
hidden state. All termination targets exclude `truncated`.

The actor--critic has two learned 256-dimensional queries (actor/value), two
8-head cross-attention blocks with 1024-dimensional FFNs, and separate
`256 -> 256 -> 18` / `256 -> 256 -> 1` output MLPs. It reads up to three
latent states and two intervening past actions. NFWM supplies all 152 tokens;
LEWM/SMWM supply one vector per frame. These are three separate policies with
the same architecture (1,844,755 parameters each), not layers inserted into
the WM Transformer. Each reward variant trains a separate copy.

Checkpoint frequency is 100 **updates**, not epochs. Extend a run by repeating
its original command with `--resume --updates 5000` and the same output directory.
The model and Adam states resume from `checkpoints/last.pt`; coefficients and
head identity must match. New checkpoints save sampler/rollout RNG state.
For legacy checkpoints the sampler stream is replayed, while a missing NFWM
private-generator state starts a documented deterministic new stream; legacy
resume is not claimed to be bitwise equivalent to an uninterrupted run.

## Stage 4: real-environment evaluation and checkpoint selection

Unlike action ranking above, this evaluation is **closed-loop in real ALE**:
encode each newly observed RGB frame, select an action, execute it, and repeat.
It uses the WM encoder and the trained policy, **not** imagined next frames or
predicted rewards. No training HDF5, decoder, or PPO collector is needed.

```bash
for HEAD in encoder predictor; do
  python actor_critic/evaluate_and_select.py \
    --model "$MODEL" --world-model-checkpoint "$WM_CHECKPOINT" \
    --actor-run-dir "$POLICY_ROOT/$HEAD" \
    --output-dir "$RUNS_ROOT/eval/${MODEL}_$HEAD" \
    --environment stochastic --checkpoint-spec all \
    --dev-episodes 30 --heldout-episodes 50 --device cuda
done
```

Use `--environment ordinary` for original single-player Boxing. **Noise 0 in
the stochastic runtime is not the ordinary single-player environment.** Both
use frame skip 5 and no sticky actions; stochastic Boxing applies Player-2
noise 0.25 on each emulator microframe. Evaluation reports unclipped real
episode return, not the reward head's predicted return.

Selection maximizes DEV mean return (greedy actions), breaking ties by later
update. `all` evaluates every saved checkpoint; e.g. `--checkpoint-spec
2000,3000,4000,5000` evaluates a coarser grid without changing save frequency.
DEV uses seeds starting at 310001; the disjoint held-out set starts at 510001.
Held-out results never select checkpoints. Outputs include per-episode records,
bootstrap intervals, DEV ranking, `selection.json`, and held-out results.
The historical 2000-update experiments used 10 DEV episodes; pass
`--dev-episodes 10 --heldout-seed-start 410001` to match that evaluation budget.
A fixed update budget is not a guarantee of convergence.

To evaluate one existing checkpoint directly:

```bash
python actor_critic/evaluate_boxing_closed_loop.py \
  --model "$MODEL" --world-model-checkpoint "$WM_CHECKPOINT" \
  --actor-checkpoint /path/to/actor_critic_update_002000.pt \
  --rom-opponent-noise-epsilon 0.25 \
  --output-dir "$RUNS_ROOT/eval/single_policy" --num-episodes 50 --device cuda
```

Omit `--rom-opponent-noise-epsilon` for ordinary Boxing. With explicit checkpoint
paths, the supplied actor checkpoint already determines which reward-head-trained
policy is evaluated. `--reward-head` selects a policy only when using a bundle.

## Portable checkpoint releases

Checkpoint downloads are **not published yet**. The code is ready to consume
relocatable releases produced by this exporter; it does not assume any author
machine paths exist. Export one bundle per model after DEV checkpoint selection:

```bash
python boxing/export_checkpoint_bundle.py \
  --model "$MODEL" --world-model-checkpoint "$WM_CHECKPOINT" \
  --reward-head-checkpoint "$HEAD_CHECKPOINT" \
  --encoder-policy /path/to/selected_encoder_policy.pt \
  --predictor-policy /path/to/selected_predictor_policy.pt \
  --environment stochastic --output-dir "bundles/${MODEL}_boxing"
```

The bundle contains WM weights with the companion `config.yaml`, the separate
two-head checkpoint, both independently trained policy checkpoints, and
`bundle.json` with relative paths, model/environment metadata and SHA-256 hashes.
Weights are copied byte-for-byte, preserving WM/head/policy identity checks.
Historical checkpoint metadata may mention old training paths; loaders use the
explicit local paths and do not open those historical dataset/output locations.
Only load trusted PyTorch checkpoints (`torch.load` uses pickle).

After moving/downloading that directory to another machine:

```bash
python actor_critic/evaluate_boxing_closed_loop.py \
  --bundle /path/to/downloaded/nfwm_boxing --reward-head encoder \
  --output-dir runtime/eval/nfwm_encoder --num-episodes 50 --device cuda
```

Repeat with `--reward-head predictor`, or a LEWM/SMWM bundle. Bundle metadata
selects the correct ordinary/stochastic environment and all files are checked.
A **WM checkpoint alone is insufficient for actor--critic evaluation**: it
also needs the trained policy. Reward heads are needed for policy training and
open-loop reward-based evaluation; they are included in bundles for completeness
but are not executed by real-environment policy evaluation.

## Tests

```bash
python -m pytest boxing/tests -q
```

Unit tests do not need datasets, ROMs or checkpoints. Real-model integration
requires user-supplied trusted checkpoints and the downloaded training split.
See [VALIDATION.md](VALIDATION.md) for the release checks and their scope.

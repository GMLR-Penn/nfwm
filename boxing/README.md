# Boxing Training and Evaluation

This directory provides a supplied-data workflow for NFWM, LeWM, and SMWM on
Atari Boxing. It does not contain policy training, environment wrappers, data
collection, dataset splitting, or dataset files.

## Data contract

World-model training expects separate train and validation HDF5 files. Each
file has an `episodes` group, and each episode contains:

```text
observations  uint8   (transitions + 1, 96, 96, 3)
actions       integer (transitions,) with values in [0, 17]
rewards       numeric (transitions,)
terminated    bool    (transitions,)
truncated     bool    (transitions,)
```

The root `frameskip` attribute must be `5`. The separately trained state head
also requires `schema_version="boxing-rgb-episodes-v1"` and `split="train"` or
`split="test"` on the corresponding file. Clips never cross episode
boundaries.

Set runtime locations before training:

```bash
export TRAIN_H5=/absolute/path/to/boxing_train.h5
export VAL_H5=/absolute/path/to/boxing_test.h5
export RUNS_ROOT=/absolute/path/to/runs
export NFWM_RUNTIME_ROOT="$RUNS_ROOT/nfwm_runtime"
export STABLEWM_HOME="$RUNS_ROOT/stablewm"
export WANDB_DIR="$RUNS_ROOT/wandb"
mkdir -p "$RUNS_ROOT" "$NFWM_RUNTIME_ROOT" "$STABLEWM_HOME" "$WANDB_DIR"
```

No HDF5 file is tracked by git.

## Joint predictor head

All three Boxing presets include the same detached reward/termination probe on
the action-conditioned predictor hidden state. This head is trained jointly
with world-model training while its loss is prevented from changing predictor
features.

Run NFWM from the repository root:

```bash
(
  cd nfwm
  python train.py --config-name=nfwm data=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir=nfwm_boxing \
    output_model_name=nfwm_boxing
)
```

Run LeWM:

```bash
(
  cd models/lewm
  python train.py --config-name=lewm data=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir=lewm_boxing \
    output_model_name=lewm_boxing
)
```

Run SMWM:

```bash
(
  cd models/smwm
  python train.py --config-path=config/train --config-name=boxing \
    data.dataset.path="$TRAIN_H5" \
    data.dataset.validation_path="$VAL_H5" \
    subdir=smwm_boxing \
    output_model_name=smwm_boxing
)
```

The presets use 50 epochs, batch size 128, one GPU, bfloat16 precision, and
natural plus termination-focused validation. Hydra overrides may be appended
to any command. W&B behavior is controlled by each model config through
`wandb.enabled` and `wandb.config`.

## State-only head

The second head is trained after world-model training. It reads only
`encode(observation[t+1])["emb"]` and predicts `reward[t]` and termination. The
world model is frozen, the action and predictor history are not inputs, and
the checkpoint records the exact world-model SHA-256 hash.

```bash
python boxing/train_state_reward_head.py \
  --model nfwm \
  --checkpoint /absolute/path/to/world_model_checkpoint.pt \
  --train-dataset "$TRAIN_H5" \
  --val-dataset "$VAL_H5" \
  --output-dir "$RUNS_ROOT/state_head/nfwm" \
  --device cuda:0
```

Use `--model lewm` or `--model smwm` with the corresponding checkpoint. The
trainer writes `checkpoints/last.pt`, `checkpoints/best.pt`, periodic
checkpoints, JSONL metrics, and a `COMPLETE` marker. Pass `--resume` to continue
an interrupted run.

## Offline evaluation

The evaluator consumes a prepared HDF5 benchmark with
`schema_version="boxing-counterfactual-action-ranking-v1"`. It never launches
ALE or creates data. Candidate action sequences are rolled out open-loop and
ranked by summed predicted immediate reward.

Evaluate the jointly trained predictor head:

```bash
python boxing/evaluate_action_ranking.py \
  --model nfwm \
  --checkpoint /absolute/path/to/world_model_checkpoint.pt \
  --dataset /absolute/path/to/boxing_action_ranking.h5 \
  --reward-head predictor \
  --output-dir "$RUNS_ROOT/evaluation/nfwm_predictor" \
  --device cuda:0
```

Evaluate the separately trained state head:

```bash
python boxing/evaluate_action_ranking.py \
  --model nfwm \
  --checkpoint /absolute/path/to/world_model_checkpoint.pt \
  --dataset /absolute/path/to/boxing_action_ranking.h5 \
  --reward-head state \
  --state-head-checkpoint "$RUNS_ROOT/state_head/nfwm/checkpoints/best.pt" \
  --output-dir "$RUNS_ROOT/evaluation/nfwm_state" \
  --device cuda:0
```

Replace `nfwm` with `lewm` or `smwm` as needed. Keep each checkpoint beside
its saved `config.yaml`; SMWM expects `config.yaml` in the run directory above
the `checkpoints/` directory. Outputs include per-candidate predictions,
per-reference CSV metrics, and a bootstrapped JSON summary.

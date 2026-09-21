# NFWM

Visual world modeling with invertible representations and action-conditioned
prediction. This repository provides NFWM, LeWM, and SMWM training and evaluation
on PushT, Cube, Reacher, TwoRoom, Teleport TwoRoom V5, LIBERO, and Stochastic Boxing.

[Datasets and checkpoints](https://huggingface.co/datasets/PeterLiZijia/nfwm)
| [Reproduction protocol](docs/reproduction.md)
| [Stochastic Boxing recipe](docs/boxing.md)

## Quick Start

Use Python 3.10 and a CUDA-compatible PyTorch installation. Run commands from the
checkout root:

```bash
git clone https://github.com/peter-lizijia/nfwm.git
cd nfwm
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m world_models download --task pusht --model nfwm --data-root ./artifacts
python -m world_models evaluate --task pusht --model nfwm \
  --data-root ./artifacts --output ./outputs/pusht_nfwm.json
```

Use `--model lewm` or `--model smwm` for either baseline. Use `--task cube`,
`reacher`, `tworoom`, `teleport`, `libero`, or `boxing` for another environment.
Downloads are task-specific, revision-pinned, resumable through Hugging Face,
and SHA-256 verified. No cluster paths or Slurm installation are needed.

Set `NFWM_DATA_ROOT` to avoid repeating `--data-root`. Check available disk
space before downloading training data: the complete collection is large.
For headless environment rendering, set `MUJOCO_GL=egl` and
`PYOPENGL_PLATFORM=egl`; software rendering may require `osmesa` instead.

## Train

```bash
python -m world_models download --task pusht --model nfwm \
  --data-root ./artifacts --training

python -m world_models train --task pusht --model nfwm \
  --data-root ./artifacts --output ./outputs/pusht_nfwm

python -m world_models evaluate --task pusht --model nfwm \
  --data-root ./artifacts \
  --checkpoint ./outputs/pusht_nfwm/epoch_010.pt \
  --output ./outputs/pusht_nfwm/evaluation.json
```

The same commands train LeWM and SMWM. Each epoch saves model weights and a full
training-resume checkpoint. Resume with `--resume PATH_TO_LIGHTNING_CKPT`;
use `--seed N` for an additional training run. The published checkpoints are
evaluation bundles, not optimizer-state snapshots.

Settings are in `configs/<task>/<model>.yaml`. A custom YAML can be supplied
with `train --config FILE`. The release uses a batch size of 128, six data
workers, and a context window of up to three frames.

| Task | Training Epochs | NFWM Inverse Weight | Image Noise |
|---|---:|---:|---:|
| PushT | 10 | 0.03 | 0.05 |
| Cube | 10 | 10 | 0.05 |
| Reacher | 10 | 20 | 0.05 |
| TwoRoom | 10 | 0.1 | 0.05 |
| Teleport V5 | 150 | 1 | 0.05 |
| LIBERO | 30 | 10 | 0.08 |
| Stochastic Boxing | 50 | 0.1 (categorical CE) | 0.05 (NFWM only) |

Boxing adds frozen predictor reward/termination training, scratch BC (30K,
sampled DEV selection), and imagination RL (20K, KL=0.1). Run the complete
pipeline with `train --task boxing --model nfwm --stage all`. Its released
policies use final 20K checkpoints; NFWM uses conditional-mean policy inputs
while dynamics remain sampled. See [the full recipe](docs/boxing.md).

## Evaluate

Planning settings live in `configs/planning/`. The standard tasks use the
released episode-disjoint split and identical fixed planning slices across
models. Teleport uses V5 training data and paired Fixed-Y evaluation.
Results include the protocol, evaluation seed, checkpoint epoch, and timing.

LIBERO evaluates full-task action selection on the fixed pool of 50 scenes
and 50 pi0.5-generated noisy candidates per scene. It requires the additional
[LIBERO environment setup](docs/reproduction.md#libero-environment):

```bash
python -m world_models download --task libero --model nfwm --data-root ./artifacts
python -m world_models evaluate --task libero --model nfwm \
  --data-root ./artifacts --output ./outputs/libero_nfwm.json
```

Evaluation replays selected actions in the simulator and checks the native
task success predicate, not an image-distance threshold.

See [the protocol and provenance notes](docs/reproduction.md) before interpreting
historical checkpoints, changing seeds, or comparing new training runs.

## Code Layout

```text
world_models/
  nfwm.py                 invertible state encoder and dynamics predictor
  flow.py                 shared flow and attention primitives
  reader.py               inverse-dynamics query readout
  lewm_jepa.py             LeWM
  smwm_jepa.py             SMWM
  lewm_module.py           shared baseline transformer and action embedding
  training.py             common trainer, exact preprocessing, epoch saves
  evaluation.py           CEM and fixed evaluation manifests
  libero_evaluation.py     fixed-pool action selection and simulator replay
  envs/                   Teleport and LIBERO reset adapters
configs/
  <task>/<model>.yaml      training presets
  planning/               evaluation protocols
  artifacts.json          checkpoint inventory and integrity hashes
tests/                    model and protocol regression checks
boxing/                   discrete actions, latent policy, reward stages, Atari runtime
```

Boxing uses the same canonical world-model files and CLI, with task-specific
YAML under `configs/boxing/`. Install its additional environment dependencies
with `pip install -r requirements-boxing.txt`. Its unchanged 50% P2-replacement
dataset and WM/reward/final-policy checkpoints are on the same Hugging Face
repository. Evaluation is sampled closed-loop actor execution, not CEM.

```bash
python -m pytest tests/ -q
```

See [release validation](docs/validation.md) for the numerical-equivalence and
end-to-end checks performed before publication.

LeWM/SMWM code retains its upstream licenses. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

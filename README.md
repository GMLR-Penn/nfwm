<p align="center">
  <img src="assets/readme/nfwm-mark.svg" width="72" height="72" alt="NFWM logo">
</p>

<h1 align="center">NFWM</h1>
<h3 align="center">Normalizing Flows are Capable World Models</h3>

<p align="center">
  <strong>Invertible representations. Stochastic futures. Planning in latent space.</strong>
</p>

<p align="center">
  <strong>Zijia Li</strong><sup>1,*</sup> ·
  <strong>Yong-Hyun Park</strong><sup>1,*</sup> ·
  <strong>Shusheng Yang</strong><sup>2</sup> ·
  <strong>Jiatao Gu</strong><sup>1,&dagger;</sup><br>
  <sup>1</sup>University of Pennsylvania &nbsp; <sup>2</sup>New York University<br>
  <sup>*</sup>Equal contribution. &nbsp; <sup>&dagger;</sup>Corresponding author.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-coming_soon-6B7280?style=flat-square" alt="arXiv link coming soon">
  <a href="https://github.com/peter-lizijia/NFWM-Project-Page"><img src="https://img.shields.io/badge/Project_Page-Website-2563EB?style=flat-square" alt="Project Page: Website"></a>
  <a href="https://huggingface.co/datasets/PeterLiZijia/nfwm"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Datasets-F5C542?style=flat-square" alt="Hugging Face datasets"></a>
  <a href="https://huggingface.co/datasets/PeterLiZijia/nfwm/blob/main/checkpoints/README.md"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Checkpoints-0F766E?style=flat-square" alt="Pretrained checkpoints"></a>
</p>

<!-- Replace the unlinked arXiv badge when the paper URL is available.
     Project Page intentionally links to its repository until a live URL is supplied. -->

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#demos">Demos</a> ·
  <a href="#train">Training</a> ·
  <a href="#evaluate">Evaluation</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a>
</p>

---

NFWM jointly learns an invertible observation representation and stochastic
dynamics through exact conditional maximum likelihood. The encoder's inverse
provides observation generation without a separately trained decoder, connecting
prediction and planning in latent space with visualizing possible futures.

This repository provides NFWM, LeWM, and SMWM training and evaluation on PushT,
Cube, Reacher, TwoRoom, Teleport TwoRoom, LIBERO, and Stochastic Boxing.

| 🧩 Preserve information | 🎲 Model uncertainty | 🎯 Plan and act |
|---|---|---|
| An invertible encoder maps observations to latent states and back. | An action-conditioned predictor models a distribution over future states. | Evaluate with latent-space planning, action selection, or an imagination-trained policy. |

<a id="demos"></a>
## 🎬 A Glimpse of NFWM

<p align="center">
  <img src="assets/readme/pusht-planning.gif" width="800" alt="Recorded PushT example: CEM candidate paths, expert reference, goal, then simulator execution">
</p>

<p align="center"><strong>From candidate plans to execution.</strong> A recorded PushT example with CEM candidate paths, an expert reference, and the goal. Earlier candidates fade to gray.</p>

<details>
<summary><strong>Two possible futures from the same context</strong></summary>

<p align="center">
  <img src="assets/readme/teleport-futures.gif" width="720" alt="NFWM decoded upper and lower Teleport futures under the same context and action sequence">
</p>

The same context and actions can produce upper- and lower-branch imagined
futures. These are selected qualitative samples, not a mode-frequency estimate.
Score denoising is used only to display the model predictions.

See the [Project Page repository](https://github.com/peter-lizijia/NFWM-Project-Page)
for more demonstrations and [media provenance](assets/readme/README.md) for
the sources and presentation details.

</details>

<details>
<summary><strong>How the model fits together</strong></summary>

<p align="center">
  <img src="assets/readme/method.png" width="560" alt="NFWM overview: invertible observation encoders and an action-conditioned probabilistic predictor trained with exact likelihood">
</p>

NFWM jointly learns an invertible observation representation and a probabilistic
dynamics predictor. The inverse encoder turns predicted latents back into
observations. Auxiliary inverse-dynamics supervision shapes the representation
for goal comparison. See the [reproduction guide](docs/reproduction.md) for
implementation and evaluation details.

</details>

<a id="quick-start"></a>
## 🚀 Quick Start

Use a CUDA-compatible PyTorch installation. Choose the environment for your task
before installing dependencies:

| Workflow | Python | Setup |
|---|---|---|
| World-model training and CEM evaluation | 3.10 | [requirements.txt](requirements.txt) |
| LIBERO evaluation | 3.12, in a separate environment | [requirements-libero.txt](requirements-libero.txt) plus the pinned simulator and reset adapters in the [LIBERO setup guide](docs/reproduction.md#libero-environment) |
| Stochastic Boxing | 3.10 | `requirements.txt` plus [requirements-boxing.txt](requirements-boxing.txt). See the [Boxing setup and ROM requirements](docs/boxing.md#install-and-evaluate). |

For PushT, run these commands from the checkout root:

```bash
git clone https://github.com/peter-lizijia/nfwm.git
cd nfwm
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m world_models download --task pusht --model nfwm --data-root ./artifacts
python -m world_models evaluate --task pusht --model nfwm \
  --data-root ./artifacts --output ./outputs/pusht_nfwm.json
```

Use `--model lewm` or `--model smwm` for either baseline. Use `--task cube`,
`reacher`, `tworoom`, or `teleport` for another CEM environment. For `libero` or
`boxing`, complete the corresponding setup above before running evaluation.
Downloads are task-specific, revision-pinned, resumable through Hugging Face,
and SHA-256 verified. No cluster paths or Slurm installation are needed.

Set `NFWM_DATA_ROOT` to avoid repeating `--data-root`. Check available disk
space before downloading training data: the complete collection is large.
For headless environment rendering, set `MUJOCO_GL=egl` and
`PYOPENGL_PLATFORM=egl`; software rendering may require `osmesa` instead.

<a id="train"></a>
## 🏋️ Train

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

<a id="evaluate"></a>
## 🎯 Evaluate

| Environment | Evaluation workflow | Configuration |
|---|---|---|
| PushT, Cube, Reacher, TwoRoom | CEM planning on fixed held-out slices | [Planning presets](configs/planning/) |
| Teleport | Open-loop CEM planning on paired branch cases | [Protocol](docs/reproduction.md) |
| LIBERO | Fixed-pool action selection and simulator replay | [Environment setup](docs/reproduction.md#libero-environment) |
| Stochastic Boxing | Closed-loop learned-policy execution | [Boxing recipe](docs/boxing.md) |

Planning settings live in `configs/planning/`. The standard tasks use the
released episode-disjoint split and identical fixed planning slices across
models. Teleport evaluates paired upper- and lower-branch cases.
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

<a id="code-layout"></a>
## 🗂️ Code Layout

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

## 📚 Documentation

| Guide | Contents |
|---|---|
| [Reproduction](docs/reproduction.md) | Dataset splits, environment setup, preprocessing, and evaluation protocols |
| [Pretrained checkpoints](https://huggingface.co/datasets/PeterLiZijia/nfwm/blob/main/checkpoints/README.md) | Downloadable model bundles and checkpoint provenance |
| [Stochastic Boxing](docs/boxing.md) | World model, reward heads, behavioral cloning, and imagination RL |
| [Release validation](docs/validation.md) | Numerical-equivalence and end-to-end checks performed before publication |

## 🤝 Acknowledgments

This release includes [LeWM](https://github.com/lucas-maes/le-wm) and
[SMWM](https://github.com/petr-ivashkov/sensorimotor-world-model) baselines.

LeWM/SMWM code retains its upstream licenses. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

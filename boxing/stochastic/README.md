# Stochastic Boxing: predictor-only reproduction workflow

This is the current supplied-data workflow for **NFWM, LEWM and SMWM**:

```text
prepared train HDF5 -> World Model (50 epochs; final checkpoint)
                    -> freeze WM -> predictor reward + termination (50 epochs)
                    -> termination eligibility -> minimum validation reward loss
                    -> fit termination calibration -> independent audit
                    -> scratch BC -> DEV-matched positive return near 12
                    -> BC initialization + imagination RL + reference KL 0.1
                    -> 20,000 actor updates -> held-out real-environment evaluation
```

There is **no encoder reward branch** in this workflow. The visual encoder is
still part of each world model; it is not deleted or selected separately.
Historical integrated encoder probe tensors remain in old WM checkpoints solely
for strict architecture/checkpoint compatibility, not as trained/used probes here.
The NFWM architecture is the **old 144 patch + 8 Gaussian-register model**, not
the query-reader architecture on the separate experimental branch. LEWM/SMWM
architectures are also unchanged.

## Installation and unchanged datasets

Run from the repository root with Python 3.10:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-boxing.txt
```

CUDA is recommended for training. The small unit tests use CPU; the standalone
head/policy/evaluation tools accept `--device cpu`. Full WM training uses the
existing GPU launcher. Activate the intended Python environment first; no local
conda paths, GPU UUIDs, local experiment directories or pre-existing runs are
required by the published implementation.

Datasets are on [Hugging Face: PeterLiZijia/nfwm](https://huggingface.co/datasets/PeterLiZijia/nfwm).
The original release and checksums are pinned in
[`../stochastic_boxing_dataset.json`](../stochastic_boxing_dataset.json).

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
export RUN_DIR=/absolute/path/to/new_stochastic_run
```

No dataset has been regenerated, resplit or rewritten:

| File | Transitions | Episodes |
| --- | ---: | ---: |
| Original materialized train | 904,569 | 799 |
| Original materialized test | 99,179 | 88 |

Observations are RGB 96x96; Player 1 has 18 actions; one decision advances five
ALE frames; sticky actions are off. Player-2 ROM-teacher actions are independently
replaced with noise at probability 0.25 per underlying emulator frame. Opponent
audit arrays are **not** model/policy inputs. The environment runtime needed for
evaluation is included under `boxing/envs/`; PPO and dataset collection are not.

The file named `*_test.h5` is used as **offline validation**, not as an untouched
final policy test. Its 88 episodes are deterministically partitioned *in memory*
into 44 head-selection/calibration-fit episodes and 44 calibration-audit episodes
(seed 20260908). The HDF5 files and train/test membership never change. Independent
policy testing uses new real-environment seeds, not this HDF5 file.

## One command, or reuse frozen World Model checkpoints

Inspect the settings without starting anything:

```bash
python boxing/stochastic/run_pipeline.py \
  --train-dataset "$TRAIN_H5" --validation-dataset "$VAL_H5" \
  --output-dir "$RUN_DIR" --dry-run
```

Run all three models sequentially on the GPU(s) exposed by your environment:

```bash
CUDA_VISIBLE_DEVICES=0 python boxing/stochastic/run_pipeline.py \
  --train-dataset "$TRAIN_H5" --validation-dataset "$VAL_H5" \
  --output-dir "$RUN_DIR"
```

For background execution, use your scheduler or a persistent tmux session. The
pipeline does not pause running work based on other users' GPU memory usage.
It does not change batch sizes or allocate artificial reservation tensors.

To skip WM training, supply `--world-model-checkpoints /path/to/world_models.json`:

```json
{
  "nfwm": "/path/to/nfwm/checkpoints/nfwm_boxing/weights_epoch_50.pt",
  "lewm": "/path/to/lewm/checkpoints/lewm_boxing/weights_epoch_50.pt",
  "smwm": "/path/to/smwm/smwm_boxing/checkpoints/last.ckpt"
}
```

NFWM/LEWM weights need the original adjacent `config.yaml`; SMWM needs the
original `config.yaml` in the parent run directory above `checkpoints/`.
Loading is strict. The source checkpoint is never overwritten.

`--stage wm|heads|bc|rl|eval|export` runs just one stage after its prerequisites.
Re-running with the same output directory skips successful recorded subprocesses;
unfinished training resumes its saved optimizer/RNG state. A failed selection or
calibration audit requires review; the pipeline never silently changes its gates.
If settings or data change, use a new output directory. Partial evaluations should
be inspected before explicitly rerunning them; they are not silently overwritten.

## Exact training and checkpoint selection contracts

The executable defaults are in [`protocol.json`](protocol.json). `--protocol`
accepts an explicitly versioned alternative; do not change settings midway through
a run. This public protocol intentionally adopts reward-first head selection,
which differs from historical H=20 runs that used a reward-plus-termination score.
Historical returns are not promised for this revised selector or a newly trained WM.

### World Model

Use 50 epochs, batch 128, seed 3072, context 3, learning rate 5e-5 and bf16.
The existing `boxing` model presets have detached auxiliary loss weights zero:
stage 1 trains the representation/dynamics, not the reward probes. Use the final
50-epoch checkpoint, not the best policy-return checkpoint. NFWM retains learned
Gaussian sigma and sampled rollout; no query-reader architecture is introduced.

### Frozen predictor reward and termination

Both outputs come from `predictor.auxiliary_head`, an MLP reading the detached
**final Transformer hidden state** at time t. They do not bypass the predictor by
feeding raw state/action directly to the reward MLP. The predictor itself uses
latent/action context through t, and the targets are `reward[t], terminated[t]`.
NFWM retains its token-wise scalar predictions followed by an arithmetic token
mean; LEWM/SMWM retain their vector readout. Pooling and head architecture are not
changed. No encoder reward head is trained or saved by this stage.

The joint head loss is:

```text
SmoothL1(predicted_reward, reward)
  + BCEWithLogits(termination_logit, terminated, pos_weight=1000)
```

Only the predictor output module is in the optimizer. The image/action encoders,
Transformer backbone and all other WM weights are frozen in eval mode. NFWM real
frames are encoded with the WM's explicit pixel/register-noise procedure; LEWM and
SMWM keep their normal preprocessing. Training is 50 full epochs, batch 128,
AdamW lr 5e-5/weight decay 1e-3, cosine decay to 5e-7. `truncated` is an episode
boundary, **not** a positive termination label. All clips remain episode-local.

After all 50 epochs, rank checkpoints by **natural validation reward SmoothL1**.
Check candidates in that order against the termination gate; choose the first
eligible candidate (earlier epoch breaks exact reward-loss ties). Termination loss
is never added to reward loss for this ranking. The gate uses two cross-fit folds
of the 44 selection episodes, with fold seed 20261009:

- finite logits/rewards; at least 10 positive transitions per fold;
- out-of-fold calibrated termination NLL and Brier each at most 1.25 times the
  constant-prevalence baseline;
- mean predicted termination probability / actual prevalence in [0.25, 4].

The monotone calibration is `scale * logit + bias`, initialized with the analytical
`bias = -log(1000)` correction. Fit on the 44 selection episodes after choosing the
head, then audit once on the other 44 episodes. Audit requires at least 20 positive
transitions, finite reward outputs, and calibrated NLL/Brier no worse than raw
scores. If it fails, stop; do not search checkpoints using those audit episodes.
These are predeclared eligibility checks, not a guarantee of perfect imagined
termination predictions. Calibration never changes the reward output or WM.

Artifacts are `reward_heads/MODEL/selection/selected.pt`, `selection.json`, and
`termination_calibration.json`. `best_reward_unfiltered.pt` is diagnostic only:
it must not bypass the termination gate. The selected checkpoint is inference-only;
`reward_heads/MODEL/checkpoints/last.pt` is the resumable head-training checkpoint.

### Scratch BC and matched initialization

BC learns dataset actions from the frozen latent context, with contexts cycling
through lengths 1, 2 and 3. It uses supervised action cross-entropy with coefficient
0.5, batch 32, lr 1e-4, no imagination/value/entropy/global-prior loss. No existing
policy weights are loaded. Checkpoints preserve the scratch provenance and RNGs.

The default candidate budgets are NFWM up to 10K updates (5K and 10K candidates),
LEWM/SMWM up to 1K (every 50 updates). All candidates use the same 30 DEV episodes.
Choose a triple with each DEV mean in **[10,14]**, positive, and maximum inter-model
gap <=3; prefer mean closest to 12, then smaller gap, then fewer total BC updates.
The earlier experiment selected NFWM 10K / LEWM 550 / SMWM 850, with DEV means
11.07 / 12.63 / 12.20. These numbers are references, not guaranteed convergence
targets. If a new WM has no eligible triple, stop and inspect `BC_NEEDS_REVIEW.json`;
never use held-out returns or add action noise to force a desired score.

Matching mean return does not match representations, action distributions, BC
training duration or true ability. This is a matched-start comparison, not an
equal-BC-compute benchmark. The initial reference checkpoint is then fixed.

### Imagination RL

Initialize the actor/value network from the selected BC checkpoint with a fresh
optimizer. Freeze a separate copy as the conditional KL reference. First do 1K
critic-only updates with actor/shared features frozen, then exactly **20K actor
updates**. Internal checkpoint update numbers include warmup (21K = 20K actor).

```text
L = L_REINFORCE + 0.5 L_value - 0.001 entropy
    + 0.1 KL(current policy || frozen BC policy)
```

There is **no ongoing BC loss** and no global action-frequency prior KL. The BC
reference sees the same latent/action history as the current policy. H=20,
gamma=0.985, lambda=0.95, z-score advantages, batch 32, lr 1e-4, gradient clip 1.
NFWM actor/critic/reference use conditional means during imagination while the
world trajectory remains sampled; predictor reward/termination use that sampled
world context. The initial real observation still uses the matched noisy encoder.
LEWM/SMWM retain deterministic latent dynamics. Training never queries real ALE
transitions; ALE is used only for evaluations between training segments.

## Evaluation and reporting

DEV every 1K actor updates uses 30 fixed environment seeds 13010001–13010030.
Select the secondary best checkpoint on DEV only, including BC at actor update 0.
Report **final 20K actor checkpoint** as the primary fixed-budget metric, and the
DEV-selected checkpoint as a separately labelled secondary result. Do not choose
whichever protocol favors one model after seeing test results. Keep full curves.

Each final/selected/BC checkpoint is tested on the same 50 *different* environment
seeds 13020001–13020050. Policy/evaluation RNG seed is 13030001; action choice is
greedy. Each action is followed by a real environment transition and a freshly
encoded real observation. There is no imagination/CEM planning during evaluation.
Only the actor and real-observation encoder are used; reward/termination/predictor
outputs do not supply the reported return.

These are **one policy training seed**, evaluated across many environment seeds,
not 50 independently trained policies. Episode-bootstrap confidence intervals do
not capture training-seed variability. Multiple independent training seeds are
needed for robust algorithm comparisons. A historical highest DEV point is not
automatically a stable policy, and a final point can also fluctuate.

## Downloaded checkpoint: evaluate without a dataset

No pretrained downloads are added by this code release. A publisher can export a
trusted set of existing checkpoints without modifying their bytes:

```bash
python boxing/stochastic/checkpoint_bundle.py \
  --model nfwm --world-model-checkpoint /path/to/world.pt \
  --head-checkpoint /path/to/selected.pt --calibration /path/to/termination_calibration.json \
  --bc-checkpoint /path/to/selected_bc.pt --actor-checkpoint /path/to/actor_critic_update_021000.pt \
  --output-dir /path/to/new_bundle
```

The bundle has one predictor policy, WM weights + architecture config, predictor
head, termination calibration and frozen BC reference, with relative paths and
SHA-256 links. New head files contain only predictor weights; the loader can also
read historical dual-head files by ignoring the unused encoder entry. Old files
are not rewritten because existing actors/calibrations refer to their exact hashes.

```bash
python boxing/stochastic/evaluate_policy.py \
  --bundle /path/to/downloaded_bundle --output-dir /path/to/new_eval --device cuda
```

Alternatively, pass `--model`, `--world-model-checkpoint` and `--actor-checkpoint`
directly. No dataset, PPO, BC reference or reward head is needed for real-environment
inference in that explicit-checkpoint mode. The correct installed Boxing ROM is
required; the runtime resolves it through ALE or accepts
`--rom-opponent-rom-path /path/to/boxing.bin`. ROM bytes are not redistributed.
Only load PyTorch checkpoints from a trusted source (`weights_only=False` is
necessary for historical artifacts).

## Checks

```bash
python -m pytest -q boxing/tests/test_stochastic_predictor_pipeline.py
```

Tests cover frozen gradients, predictor-only heads, reward-only ranking,
termination cross-fit separation, BC matching without heldout leakage, BC/RL
command contracts, detached reference KL, critic-only warmup, sampled dynamics
with mean actor inputs, and calibration provenance. Per-stage logs, commands,
RNG states, source hashes and evaluation episode records are saved under RUN_DIR.
See [VALIDATION.md](VALIDATION.md) for the release checks and their limits.

# Reproduction Protocol

This page describes the six robotics tasks. [Stochastic Boxing](boxing.md)
uses the same model implementations with discrete actions, 96x96 baseline
encoders, and its own predictor-head/BC/imagination-RL YAML recipe.

## Models

NFWM maps 96x96 RGB observations into 144 invertible 192-dimensional patch
tokens. The encoder has four autoregressive flow blocks, each with three
transformer layers. An independent two-layer transformer reads these tokens
using eight learned queries for inverse dynamics. Queries are not appended to
the flow state or included in the planning cost.

The dynamics predictor has six action-conditioned transformer layers, a context
window of three frames, and learned diagonal Gaussian scale. Inverse dynamics
uses the difference of normalized query readouts to recover detached encoded
actions. The loss is per-dimension conditional Gaussian NLL, minus the target
frame's flow log determinant, plus the weighted inverse-dynamics objective.
There is no stop-gradient on visual prediction targets.

LeWM and SMWM retain their model-specific preprocessing and objectives. Both
use a 224x224 ViT-tiny encoder with 14x14 patches, CLS readout, projection MLPs,
and action-conditioned prediction. LeWM uses SIGReg; SMWM predicts normalized
raw action blocks with its inverse head. The baseline encoder is trained from
scratch. See the YAML files for exact model and optimizer settings.

## Data And Training

The four standard tasks use physical, episode-disjoint 90/10 HDF5 splits,
following the SMWM episode-split algorithm with split seed 3072. This is not
evaluation on the training file. The released evaluation episodes have also
been used for hyperparameter screening; they are not an additional untouched
test set after selection.

Training reads observations every five raw steps and concatenates all five
actions in each block. Four observations supervise three adjacent transitions.
NFWM adds image noise after floating-point conversion and resizing. LeWM
normalizes RGB before resizing during training; SMWM resizes uint8 data and
normalizes inside its encoder. These operations intentionally retain the
source implementations' order, including their small numerical differences.
The single-camera LIBERO presets use only `pixels` and `action`, not the stored
wrist image or proprioception.

Internal clip validation splits, where configured, consume the training seed's
generator before shuffled sampling, as in the source trainer. External held-out
episode splits are fixed on disk. Changing `--seed` never rewrites those files.
SMWM's Teleport training validation uses the archived variable-target file
`datasets/teleport/training_validation.h5`. This is separate from the paired
Fixed-Y planning test and does not change its manifest.
`schedule_epochs` preserves the source run's learning-rate schedule horizon,
which can exceed the release's stopping epoch. For example, stopping an
existing 25-epoch schedule at epoch 10 is not equivalent to shortening that
schedule to 10 epochs.

The data workers return NumPy batches to reduce shared-memory pressure. The
main process reconstructs tensors and uses pinned transfer when configured.
Optional direct strided HDF5 reads preserve the sampled values and ordering.
No uint8 requantization or lossy resized cache is introduced.

## Planning

`configs/planning/cem.yaml` defines CEM: 300 candidates, 30 iterations, 30 elites,
unit initial variance, five action blocks, and five raw actions per block.
Planning uses the current observation; the predicted history grows to three
frames. No expert action history or intermediate environment observation is
provided inside a plan. Initial NFWM images receive the configured noise;
goal images are clean. LeWM and SMWM receive clean images.

NFWM samples intermediate latent states and scores the terminal conditional
mean against the goal encoding using summed patch MSE. The terminal mean
removes the final draw's noise while retaining sampled rollout history.
LeWM and SMWM score their deterministic predicted representations. No action
bound clipping is added to the source CEM search.

PushT, Cube, Reacher, and TwoRoom have a 50-raw-step execution budget with a
25-step receding horizon. Teleport executes one 25-step open-loop plan. Its
50 cases are 25 upper/lower pairs, with target y=112 and variable target x.
Goals are rendered exactly at the target, and the dataset's episode identity
restores the intended environment branch. The evaluation manifest is pinned.

An evaluation seed changes planner randomness and NFWM rollout draws, not
the test split. LIBERO keeps the published candidate pool fixed. Its NFWM
input seed is specified independently in the planning YAML. This distinction
matters when reporting variability across training versus evaluation seeds.

## LIBERO Environment

Use a separate Python 3.12 evaluation environment for LIBERO, matching its
original simulator and model runtime. Keep training and the five CEM tasks in
the Python 3.10 environment above. Both runtimes load the same checkpoint tensors.

```bash
python3.12 -m venv .venv-libero
source .venv-libero/bin/activate
python -m pip install -r requirements-libero.txt
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install --no-deps -e third_party/LIBERO
python -m world_models.setup_libero --source third_party/LIBERO \
  --config-dir ./runtime/libero-config
export LIBERO_CONFIG_PATH="$PWD/runtime/libero-config"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

The custom white-mug BDDL is included in the downloaded pool. Scene resets use
its saved episode seeds and the original uniform perturbations. Evaluation
checks the reset image against the stored initial frame and fails explicitly
on a mismatch rather than evaluating a different scene.

Each case contains 50 fixed pi0.5+noise action candidates. All candidates are
scored over their full length. A final partial block is completed with zero
motion and the last gripper command; the same padded actions are executed.
The success criterion is the native LIBERO task predicate during execution.
The mean candidate success rate is 26.04%, and every case contains at least one
successful candidate. This is a difficulty-calibrated, success-conditioned
ranking benchmark, not an unbiased estimate of the expert policy's success.

The released outcome cache records all candidates' previously verified native
success labels for auditing pool difficulty. The evaluator still restores the
environment and executes the selected actions; it does not replace simulator
success with a lookup or an image-distance threshold.

## Checkpoint Provenance

`configs/artifacts.json` records each selected checkpoint's epoch, training
seed, exported SHA-256, original checkpoint SHA-256, and training-data note.
Bundles contain exact parameter/buffer tensors, architecture, normalization
statistics, and provenance. Optimizer states are not included. The SMWM ViT
module names were translated for the pinned Transformers version without
changing tensor values.

Historical LIBERO LeWM/SMWM weights were trained on the earlier collection.
The current regenerated training dataset is provided for new runs; it is not
claimed to reproduce those historical training episodes. Their original
evaluation normalization is included in the corresponding checkpoint bundles.

Reproduction tests check model forwards, planning costs, gradients, and
preprocessing. Identical tensors and algorithms do not guarantee bitwise
identical training trajectories or success rates across GPU types, CUDA,
simulator, and library versions. Keep the released software versions and record
both training and evaluation seeds for comparisons.

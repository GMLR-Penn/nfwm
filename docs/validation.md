# Release Validation

The publication code was checked against the research implementation before
release. Checks below distinguish the original robotics release from Boxing.

## Robotics release

The following checks passed for the six robotics tasks:

- All 18 checkpoint exports retain the original parameter and buffer values;
  each bundle loads strictly and has a verified SHA-256 digest on Hugging Face.
- All three models initialize identically from the same seed.
- Encoder, predictor, inverse readout, likelihood, planning costs, and NFWM
  gradients match the source in 209 exact CPU comparisons.
- NFWM's complete BF16 training objective and 192 gradient tensors match on
  the same GPU with the same inputs and random seeds.
- Image preprocessing matches for 96-, 128-, and 224-pixel source images.
  Sampled clips and action blocks match between the original and pinned HDF5
  reader versions on all four standard environments.
- Each model completes a small training run, exports epoch weights, and
  resumes from a full training checkpoint.
- All 15 model/environment combinations for CEM complete a reduced-budget
  simulator smoke test. The public CEM configuration is not reduced.
- Each LIBERO model scores all 50 candidates for a test scene and replays the
  selected sequence in the native simulator; reset images and cached outcomes
  match. These are integration checks, not a new performance estimate.
- LeWM and SMWM's 50 candidate scores match the historical evaluator exactly
  on the checked scene. A positive native-success replay control also passes.

## Stochastic Boxing release

- The three released epoch-50 WMs, selected predictor heads, calibrations and
  final 20K policies load strictly; all cross-artifact hashes match. Unused
  encoder probes and optimizer/RNG state are omitted from inference exports.
- On real dataset clips with fixed seeds, encoded features, one-/two-/three-frame
  context predictions, predictor reward/termination, inverse-action outputs,
  five-step sampled rollouts, conditional-mean NFWM policy inputs and actor/value
  outputs match the original experiment code exactly on CPU.
- The complete train-mode objectives and all **795 active gradient tensors**
  match exactly: 193 NFWM, 298 LEWM and 304 SMWM tensors. This includes train-mode
  dropout, noisy NFWM encoding and the original inverse/SIGReg losses.
- Each model completed a reduced-budget CPU run through WM training, frozen
  reward/termination training, scratch BC, imagination RL and policy resume.
- Each model completed two full sampled real-environment episodes at 50% P2
  replacement. This is an integration smoke test, not a new performance estimate.
- Strict loading and the full regression suite also pass with Transformers
  5.2.0 (the shared requirements version). Numerical and pipeline tests used
  PyTorch 2.11.0 and Transformers 5.5.0; the compatibility run used PyTorch 2.11.0
  with Transformers 5.2.0. The entire Boxing pipeline has not been rerun under
  the exact PyTorch 2.10.0 core lock; no such validation is claimed.

Run the complete regression suite with `python -m pytest tests/ -q` in the core
training environment. See [reproduction.md](reproduction.md) and
[boxing.md](boxing.md) for provenance and cross-hardware limitations. These
tests verify active computations, not bitwise-identical scratch retraining or
new multi-training-seed performance.

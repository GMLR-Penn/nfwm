# Release verification: 2026-09-12

The code was checked in an independent publication clone. Existing experiment
directories and running training processes were not changed. No complete new
training run or pretrained-checkpoint publication is claimed by this release.

## Automated checks

`python -m pytest -q boxing/tests`: **35 passed** (CPU, no ROM required).

The tests include the legacy interfaces and the new predictor-only contracts:
frozen backbone gradients; head checkpoint identity; reward-first ranking;
termination cross-fit separation; rejecting the lowest-reward-loss candidate
when termination is invalid; auditing only after selection; matched BC starts;
BC initialization/reference KL; critic warmup; NFWM mean actor inputs with sampled
world dynamics; calibration provenance; fixed-budget validation; and relocated
bundle integrity/tamper rejection for all three model types.

Python compilation, CLI help, pipeline dry-run and `git diff --check` passed.
Each of the three original WM launchers resolved its full Hydra configuration
with batch 128, 50 epochs, seed 3072, bf16 and zero auxiliary-head loss weights.

## Real-artifact integration checks

Using trusted old-architecture NFWM, LEWM and SMWM checkpoints and the unchanged
stochastic Boxing HDF5 files, each model passed:

1. Strict model/policy loading, real image encoding and one-step prediction.
2. Predictor reward/termination training on one actual batch of 128 clips plus
   short validation. Only the predictor output head received gradients.
3. Three scratch BC updates at batch 32.
4. One critic-only warmup update and two imagination actor updates at batch 32,
   H=20, KL=0.1, using the scratch BC reference and existing audited predictor
   heads/calibration. The WM and reference policy remained detached.
5. Export of an existing trained predictor policy and its matching artifacts,
   moving the bundle to another directory, checksum verification, and a complete
   real-ALE stochastic Boxing episode using the bundle-only evaluation command.

The one-episode smoke returns are not benchmark results. These checks do not
establish convergence, validate new 50-epoch heads on every checkpoint, or promise
that a newly trained WM will produce an eligible near-12 BC triple. The complete
new reward-first protocol must still be run to obtain its scientific results.

The supplied train/test file SHA-256 values were rechecked against the pinned
dataset manifest. No observations, action labels, termination labels, splits,
ROMs, datasets, checkpoints or data-collection code are added to this release.

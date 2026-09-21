# Release Validation

The publication code was checked against the research implementation before
release. The following checks passed:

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

The local regression suite is `python -m pytest tests/test_release.py -q`.
Run it in the core training environment. See [reproduction.md](reproduction.md)
for runtime versions, data provenance, and cross-hardware reproducibility
limitations. The separate Boxing workflow retains its own validation records.

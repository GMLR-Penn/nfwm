# Release validation

The portable Boxing release was checked on 2026-09-05. These checks validate
code paths and checkpoint compatibility, not policy convergence or benchmark
performance.

## Automated contracts

```bash
python -m pip check
python -m pytest boxing/tests -q
```

The tested dependency set had no broken requirements; all 22 CPU unit tests
passed. Coverage includes episode boundaries, current-state encoder rewards,
detached dual heads, actor dimensions and gradients, checkpoint relocation and
checksums, and DEV-only selection with disjoint held-out seeds.

## Integration checks performed

For each of NFWM, LEWM and SMWM, trusted existing experiment checkpoints were
exported and moved to a different directory before loading. Both independently
trained encoder-reward and predictor-reward policies loaded successfully.

Each model passed eight short checks: one update and a resumed second update
for each policy, real-ALE evaluation for each policy, a frozen dual-head update,
and fresh WM training through the portable launcher. This is 24 checks total.
Training used small synthetic HDF5 fixtures; WM checks ran two epochs with one
training batch per epoch to exercise the warmup scheduler. Policy checks used
batch size 2 and imagination horizon 2, with BC and KL enabled and zero WM
gradients. Evaluation used a test-only three-step Gymnasium TimeLimit to check
real transitions and completed result serialization; it was not a full-game
return measurement.

The checks also passed with the resolved release requirements in a separate
Python 3.10 virtual environment. That environment reused the host's existing
PyTorch/CUDA packages through `--system-site-packages`; changed dependency
versions were installed only into the validation environment. This was not a
clean-machine or GPU throughput test.

Ordinary and stochastic evaluation environments were additionally compared
step-by-step with the original experiment environments: paired seed/reset
no-ops and 40 prescribed actions produced identical raw RGB observations,
rewards, termination flags and truncation flags.

No experiment checkpoints, datasets, ROMs or host environment snapshots are
included in git. Full-size retraining and DEV/held-out evaluation use the
commands in [README.md](README.md).

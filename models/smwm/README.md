# SMWM Boxing Snapshot

This directory contains the SMWM planning training files needed for the
supplied-data Atari Boxing experiment. The implementation is based on
[petr-ivashkov/sensorimotor-world-model](https://github.com/petr-ivashkov/sensorimotor-world-model)
and retains its MIT license in `LICENSE`.

The Boxing additions provide an episode-safe HDF5 reader, discrete Atari action
embeddings, and the detached joint reward/termination predictor head. See
[`boxing/README.md`](../../boxing/README.md) for training and evaluation.

# SMWM Boxing Snapshot

This directory contains the SMWM planning training files needed for the
supplied-data Atari Boxing experiment. The implementation is based on
[petr-ivashkov/sensorimotor-world-model](https://github.com/petr-ivashkov/sensorimotor-world-model)
and retains its MIT license in `LICENSE`.

The Boxing additions provide an episode-safe HDF5 reader, discrete Atari action
embeddings, and a reward/termination head on the final predictor features.
The release protocol freezes the finished WM and trains both the encoder-only
and predictor reward heads separately from it, then trains one Actor–Critic
policy per reward head. See [`boxing/README.md`](../../boxing/README.md) for the
complete training and closed-loop evaluation commands.

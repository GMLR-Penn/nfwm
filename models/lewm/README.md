# LeWM Boxing Snapshot

This directory contains the LeWM training files needed for the supplied-data
Atari Boxing experiment. The implementation is based on
[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) and retains its MIT
license in `LICENSE`.

The Boxing additions provide an episode-safe HDF5 reader, discrete Atari action
embeddings, and the detached joint reward/termination predictor head. See
[`boxing/README.md`](../../boxing/README.md) for training and evaluation.

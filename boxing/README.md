# Boxing task support

See [the complete training and evaluation recipe](../docs/boxing.md).

World-model architectures are shared in `world_models/`. `data.py` handles
HDF5 clips; `policy.py` is the latent attention actor-critic; `training.py`
connects to the shared WM trainer; `envs/` implements the stochastic opponent.
`stochastic/` contains predictor-head, BC, RL, calibration and evaluation stages.

Superseded encoder-head and action-ranking ablation entry points have been
retired from this release. Git history retains them; research snapshots and
local checkpoints are unchanged.

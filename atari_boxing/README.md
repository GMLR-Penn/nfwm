# ALE Boxing PPO Offline Dataset Pipeline

This directory contains a reproducible end-to-end pipeline for training a
CleanRL Atari PPO agent on `ALE/Boxing-v5`. It saves ten policies at evenly
spaced points from 10% through 100% of training, then collects approximately
100,000 complete-episode transitions per checkpoint to produce an RGB HDF5
dataset with roughly one million transitions.

Datasets, policy checkpoints, videos, and runtime artifacts are not committed
with the source code. Generate them locally with the commands below.

## Generated Reference Artifacts (Seed 1)

- Dataset: `datasets/boxing_rgb96_seed1.h5`
- Materialized training split: `datasets/boxing_rgb96_seed1_train.h5`
- Materialized test split: `datasets/boxing_rgb96_seed1_test.h5`
- Split manifest: `datasets/boxing_rgb96_seed1_splits.json`
- Validation report: `datasets/boxing_rgb96_seed1.validation.json`
- Sample videos: `datasets/boxing_rgb96_seed1_videos/`
- Ten policies: `artifacts/boxing_ppo_seed1/checkpoints/`
- Checkpoint manifest: `artifacts/boxing_ppo_seed1/checkpoint_manifest.json`
- Training episode log: `artifacts/boxing_ppo_seed1/episodes.csv`

The reference run trained for 9,998,336 environment transitions and saved ten
evenly spaced checkpoints from step 1,003,520 through step 9,998,336. The final
HDF5 file contains 1,005,301 transitions from 835 complete episodes, with
100,211 to 100,846 transitions per checkpoint. Full validation reported RGB
observations with dtype and shape `uint8 [96,96,3]`, 835 terminations, zero
truncations, episode returns in `[-8, 99]`, and a validated file size of about
2.45 GiB.

The deterministic episode-level 90/10 stratified split contains 751 training
episodes with 904,014 transitions (about 2.20 GiB) and 84 test episodes with
101,287 transitions (about 253 MiB). Their union exactly matches the source
dataset. Sample videos are desktop-player-compatible MP4 files using 384x384
nearest-neighbor display scaling, H.264 Baseline (`avc1`), `yuv420p`, and Fast
Start. Scaling is only applied for playback; HDF5 observations remain lossless
96x96 RGB frames.

## Fixed Data Contract

- Environment: `ALE/Boxing-v5`
- ALE-internal `frameskip=5`, fixed rather than randomized
- `repeat_action_probability=0.0`, with no sticky actions
- `full_action_space=False`
- Dataset frames: raw `210x160x3` RGB resized directly to `96x96x3` with
  OpenCV `INTER_AREA`, stored as `uint8`
- Policy input: CleanRL-style `4x84x84` grayscale frame stacks
- Policy actions: sampled normally from the PPO categorical distribution,
  without epsilon-greedy exploration
- Stored rewards: raw environment rewards without clipping
- `terminated` and `truncated` are stored separately

The upstream CleanRL `ppo_atari.py` targets `*NoFrameskip-v4` environments and
adds `MaxAndSkipEnv(skip=4)` outside ALE. This implementation configures ALE
itself with `frameskip=5` and deliberately removes `MaxAndSkipEnv`, preventing
an accidental 5x4 second frame skip. The PPO CNN, orthogonal initialization,
rollout collection, GAE, clipped policy and value losses, entropy bonus, and
update loop retain the CleanRL implementation structure.

## Environment Setup and Smoke Test

```bash
cd /path/to/nfwm/atari_boxing
bash setup_env.sh
.venv/bin/python smoke_test.py
.venv/bin/pytest -q
```

`smoke_test.py` checks both ALE configuration fields and the emulator frame
counter. One non-terminal environment decision must advance ALE by exactly five
frames and report:

```text
Environment: ALE/Boxing-v5
frameskip: 5
repeat_action_probability: 0.0
raw RGB shape: 210 x 160 x 3
dataset RGB shape: 96 x 96 x 3
second frame-skip wrapper: none
```

The virtual environment is created from the existing `jepa-wms` Python and
PyTorch installation. Gymnasium, ALE, OpenCV, and the remaining pipeline
dependencies are pinned exactly. The complete installed versions are written
to `runtime_requirements_frozen.txt`.

## Full Pipeline

```bash
cd /path/to/nfwm/atari_boxing
CUDA_VISIBLE_DEVICES=0 bash run_pipeline.sh
```

The equivalent individual commands are:

```bash
.venv/bin/python train_ppo.py \
  --output-dir artifacts/boxing_ppo_seed1 \
  --seed 1 \
  --total-timesteps 10000000 \
  --num-envs 32 \
  --num-checkpoints 10 \
  --async-vector-env

.venv/bin/python collect_dataset.py \
  --checkpoint-manifest artifacts/boxing_ppo_seed1/checkpoint_manifest.json \
  --output datasets/boxing_rgb96_seed1.h5 \
  --transitions-per-checkpoint 100000 \
  --collection-seed 10001

.venv/bin/python validate_dataset.py \
  --dataset datasets/boxing_rgb96_seed1.h5

.venv/bin/python split_dataset.py \
  --source datasets/boxing_rgb96_seed1.h5 \
  --train-output datasets/boxing_rgb96_seed1_train.h5 \
  --test-output datasets/boxing_rgb96_seed1_test.h5 \
  --manifest datasets/boxing_rgb96_seed1_splits.json
```

The collector writes episodes atomically and supports resuming. If interrupted,
run the same command again to continue after the last completely written
episode. Collection stops only after a checkpoint reaches its transition
target, so the final complete episode usually makes the count slightly larger
than 100,000. Overwriting an existing training run or dataset requires an
explicit `--overwrite` flag.

If the collector is terminated with `SIGKILL` instead of exiting normally, the
HDF5 file may retain an open-for-write superblock flag. First verify that no
process holds the file with `fuser -v <dataset>`. Then run
`h5clear -s <dataset>` to clear the flag before resuming the original command.
An episode is first written to a temporary group and renamed only after it is
complete, so incomplete episodes never appear in the visible dataset.

## Environment and Episode Semantics

The training wrapper order, from innermost to outermost, is:

```text
ALE(frameskip=5, sticky=0)
-> RecordEpisodeStatistics -> NoopReset -> EpisodicLife(training only)
-> FireReset(if needed) -> reward sign clip(training only)
-> Resize(84) -> Grayscale -> FrameStack(4)
```

The collection wrapper order is:

```text
ALE(frameskip=5, sticky=0) -> raw RGB tap -> NoopReset -> FireReset(if needed)
-> Resize(84) -> Grayscale -> FrameStack(4)
```

`NoopReset` introduces standard CleanRL initial-state randomness only during
reset. Dataset collection does not use `EpisodicLife` or reward clipping:

- `terminated` records a real game termination reported by Gymnasium and ALE.
- `truncated` records an outer time-limit truncation such as Gymnasium
  `TimeLimit`.
- The real final observation is written before reset.
- Vector autoreset is not used, so a reset observation cannot be mistaken for
  the final `next_observation`.

The training-only `EpisodicLife` behavior is the standard CleanRL PPO auxiliary
semantics. It affects value bootstrapping but does not alter ALE action
execution or offline dataset episode boundaries. `run_pipeline.sh` uses
Gymnasium `AsyncVectorEnv` to run 32 independently and explicitly seeded
training environments. This changes throughput only; it does not change the
wrapper, frame-skip, or sticky-action semantics of an individual ALE
environment. Remove `--async-vector-env` to use the original synchronous
CleanRL vector stepping behavior.

## HDF5 Schema

Images use lossless, chunked HDF5 storage with LZF by default. Each episode
stores only `T+1` images instead of explicitly duplicating both observations in
every transition:

```text
/episodes/episode_00000000/
  attrs:
    episode_id, checkpoint_id, policy_train_step, seed,
    episode_length, episode_return
  observations  uint8 [T+1, 96, 96, 3]  # RGB, lossless/chunked
  actions       int16 [T]
  rewards       float32 [T]
  terminated    bool [T]
  truncated     bool [T]
  timesteps     int32 [T]
```

Root attributes record environment settings, the resize algorithm, checkpoint
manifest, and collection seed. One million uncompressed 96x96 RGB images would
occupy about 27.6 GB. The actual HDF5 size depends on how well LZF compresses
the frames.

World-model training can use the transition adapter directly:

```python
from boxing_dataset.storage import BoxingTransitionDataset

dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1.h5")
sample = dataset[0]
# observation, action, reward, terminated, truncated, next_observation,
# episode_id, timestep, checkpoint_id, policy_train_step
```

The adapter can be passed to a PyTorch `DataLoader`. Each worker lazily opens
its own read-only HDF5 handle.

## Train/Test Split

`split_dataset.py` uses fixed seed `20260819`. Within each PPO checkpoint, it
ranks episode IDs by SHA-256 and assigns approximately 10% of complete episodes
to the test set and the remainder to training. It never splits by randomly
sampled transitions, so one trajectory cannot cross the split boundary. Every
checkpoint is represented in both train and test sets.

The train and test outputs are complete, independent, physically materialized
HDF5 files. Ordinary HDF5 hard links point to real dataset objects inside each
output file. There are no external links and no dependency on the source HDF5
file at read time. Materialization requires extra disk space, but the training
`DataLoader` can directly open the smaller output file without resolving a
split view over the source. The split manifest records every episode key,
per-checkpoint episode and transition counts, split disjointness, and exact
union coverage of the source dataset.

Use the materialized files directly during training:

```python
train_dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1_train.h5")
test_dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1_test.h5")
```

## Validation Artifacts

The validator checks shapes and dtypes, all transition-array lengths, the
`T+1` observation relationship for every episode, termination-flag positions,
reward integrity, consecutive timesteps, and episode-boundary isolation. It
produces:

- `datasets/boxing_rgb96_seed1.validation.json`
- `datasets/boxing_rgb96_seed1_train.validation.json`
- `datasets/boxing_rgb96_seed1_test.validation.json`
- `datasets/boxing_rgb96_seed1_videos/*.mp4`

Reports include total transition and episode counts, per-checkpoint transition
and episode counts, episode-return statistics, reward and action histograms,
termination and truncation counts, image format, and dataset disk size.

## References and Versions

- [CleanRL `ppo_atari.py`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari.py)
- [Arcade Learning Environment Boxing](https://ale.farama.org/environments/boxing/)
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [Minari dataset standards](https://minari.farama.org/main/content/dataset_standards/)

See `THIRD_PARTY_NOTICES.md` for attribution of CleanRL-derived code.

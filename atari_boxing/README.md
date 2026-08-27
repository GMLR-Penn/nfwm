# ALE Boxing PPO 离线数据集流水线

本目录实现了一个可复现的端到端流水线：用 CleanRL Atari PPO 在
`ALE/Boxing-v5` 上训练，在训练进度的 10%–100% 保存 10 个策略，然后每个
checkpoint 采集约 100,000 个完整轨迹 transition，最终得到约 1M transition
的 RGB HDF5 数据集。

数据集、策略 checkpoint、视频和运行产物不随源码提交，需要按下面的命令
在本地生成。

## 已生成的正式产物（seed 1）

- 数据集：`datasets/boxing_rgb96_seed1.h5`
- 物化训练集：`datasets/boxing_rgb96_seed1_train.h5`
- 物化测试集：`datasets/boxing_rgb96_seed1_test.h5`
- 划分清单：`datasets/boxing_rgb96_seed1_splits.json`
- 验证报告：`datasets/boxing_rgb96_seed1.validation.json`
- 抽样视频：`datasets/boxing_rgb96_seed1_videos/`
- 10 个策略：`artifacts/boxing_ppo_seed1/checkpoints/`
- checkpoint 清单：`artifacts/boxing_ppo_seed1/checkpoint_manifest.json`
- 训练 episode 日志：`artifacts/boxing_ppo_seed1/episodes.csv`

正式运行训练了 9,998,336 个环境 transition，并在 1,003,520 至
9,998,336 step 保存 10 个等间隔 checkpoint。最终 HDF5 含 1,005,301 个
transition、835 个完整 episode；每个 checkpoint 含 100,211–100,846 个
transition。全量验证结果为：RGB `uint8 [96,96,3]`、835 个 termination、
0 个 truncation、episode return 范围 `[-8, 99]`、验证文件大小约 2.45 GiB。
固定的 episode 级 90/10 分层切分得到：train 为 751 个 episode、904,014 个
transition（约 2.20 GiB），test 为 84 个 episode、101,287 个 transition
（约 253 MiB）。两者合计与源数据完全一致。
抽样视频为默认桌面播放器兼容的 MP4：384×384 最近邻显示、H.264
Baseline (`avc1`)、`yuv420p`、Fast Start；放大仅用于播放，HDF5 内的观测
仍是无损的 96×96 RGB。

## 固定的数据契约

- 环境：`ALE/Boxing-v5`
- ALE 内部 `frameskip=5`，固定而非随机
- `repeat_action_probability=0.0`，无 sticky action
- `full_action_space=False`
- 数据帧：原始 `210x160x3` RGB 直接用 OpenCV `INTER_AREA` 缩放到
  `96x96x3`，dtype 为 `uint8`
- 策略输入：CleanRL 风格的 `4x84x84` 灰度 frame stack
- 策略动作：从 PPO categorical distribution 正常采样，无 epsilon-greedy
- 存储 reward：原始环境 reward，不 clip
- `terminated` 和 `truncated` 分开存储

官方 CleanRL `ppo_atari.py` 原本用于 `*NoFrameskip-v4`，环境外还会应用
`MaxAndSkipEnv(skip=4)`。本实现把 ALE 本身明确配置为 `frameskip=5`，因此
有意移除了 `MaxAndSkipEnv`，从而不会出现 5×4 的二次跳帧。PPO CNN、正交
初始化、rollout、GAE、clipped policy/value loss、entropy bonus 和更新循环
保持 CleanRL 实现结构。

## 环境安装与快速验证

```bash
cd /path/to/nfwm/atari_boxing
bash setup_env.sh
.venv/bin/python smoke_test.py
.venv/bin/pytest -q
```

`smoke_test.py` 同时检查 ALE 配置字段和 emulator frame counter。非终止的
一次环境 decision 必须让 ALE 前进恰好 5 帧，并输出：

```text
Environment: ALE/Boxing-v5
frameskip: 5
repeat_action_probability: 0.0
raw RGB shape: 210 x 160 x 3
dataset RGB shape: 96 x 96 x 3
second frame-skip wrapper: none
```

虚拟环境基于现有 `jepa-wms` Python/torch 创建，但 Gymnasium、ALE、OpenCV
和其余流水线依赖均精确 pin；安装后的完整版本会写入
`runtime_requirements_frozen.txt`。

## 完整运行

```bash
cd /path/to/nfwm/atari_boxing
CUDA_VISIBLE_DEVICES=0 bash run_pipeline.sh
```

等价的分步命令为：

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

采集器按 episode 原子写入并支持续跑：如果进程中断，重新执行同一命令会
从已经完整写入的 episode 继续。每个 checkpoint 达到目标 transition 数后
才停止，因此会保留最后一条完整轨迹，实际数量通常略大于 100,000。覆盖已
存在的训练或数据集必须显式传 `--overwrite`。

如果采集进程被 `SIGKILL` 而不是正常退出，HDF5 可能保留 open-for-write
superblock 标记。确认没有进程持有文件（`fuser -v <dataset>`）后，可运行
`h5clear -s <dataset>` 清除该状态位，再执行原采集命令续跑。episode 使用
临时组完整写入后才重命名，未完成的 episode 不会出现在可见数据集中。

## 环境和 episode 语义

训练 wrapper 顺序（从内到外）为：

```text
ALE(frameskip=5, sticky=0)
-> RecordEpisodeStatistics -> NoopReset -> EpisodicLife(training only)
-> FireReset(if needed) -> reward sign clip(training only)
-> Resize(84) -> Grayscale -> FrameStack(4)
```

采集 wrapper 顺序为：

```text
ALE(frameskip=5, sticky=0) -> raw RGB tap -> NoopReset -> FireReset(if needed)
-> Resize(84) -> Grayscale -> FrameStack(4)
```

`NoopReset` 只在 reset 时创建标准 CleanRL 初始状态随机性。数据采集不使用
`EpisodicLife` 和 reward clipping，因此：

- `terminated` 是 Gymnasium/ALE 报告的真实游戏终止；
- `truncated` 是 Gymnasium `TimeLimit` 等外层时间限制报告的截断；
- final transition 先写入真实 final observation，随后才 reset；
- 不使用 vector autoreset，reset observation 不可能冒充 final
  `next_observation`。

训练使用的 `EpisodicLife` 是标准 CleanRL PPO 辅助语义，只影响 value
bootstrap；不会改变 ALE 的 action 执行，也不会进入离线数据集边界。
`run_pipeline.sh` 使用 Gymnasium `AsyncVectorEnv` 并行运行 32 个彼此独立且
显式播种的训练环境；这只改变吞吐率，不改变单个 ALE 环境的 wrapper 或
frameskip/sticky-action 语义。去掉 `--async-vector-env` 可使用 CleanRL 原版的
同步 vector stepping。

## HDF5 schema

图像采用 lossless、chunked HDF5（默认 LZF），每条 episode 只存 `T+1`
张图，避免显式复制 transition 的左右两张图：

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

根属性记录环境参数、resize 算法、checkpoint manifest 和采集 seed。1M 张
96×96 RGB 图像未压缩约 27.6 GB；实际 HDF5 大小取决于 LZF 对各帧的压缩率。

世界模型训练可直接使用 transition adapter：

```python
from boxing_dataset.storage import BoxingTransitionDataset

dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1.h5")
sample = dataset[0]
# observation, action, reward, terminated, truncated, next_observation,
# episode_id, timestep, checkpoint_id, policy_train_step
```

该 adapter 可传给 PyTorch `DataLoader`，并会为每个 worker 延迟打开独立的
只读 HDF5 handle。

## Train/test 划分

`split_dataset.py` 使用固定 seed `20260819`，在每个 PPO checkpoint 内按
episode ID 的 SHA-256 rank 选择约 10% 的完整 episode 进入 test，其余进入
train。它不会按 transition 随机切分，因此同一条轨迹绝不会跨越两个集合；
每个 checkpoint 在 train/test 中均有样本。

train 和 test 都是完整、独立、物理写入的 HDF5 文件。文件内是普通 HDF5
hard link 指向本文件中的真实 dataset object，不含 external link，也不依赖
源 HDF5 才能读取。物化会额外占用磁盘，但训练 DataLoader 可以直接打开较小
的目标文件，不需要在源文件上解析 split view。划分清单记录所有 episode key、
每个 checkpoint 的 episode/transition 数以及无交集、并集等于源数据等约束。

训练时直接使用：

```python
train_dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1_train.h5")
test_dataset = BoxingTransitionDataset("datasets/boxing_rgb96_seed1_test.h5")
```

## 验证产物

验证器检查 shape/dtype、所有 transition 数组长度、每条 episode 的 `T+1`
关系、终止 flag 位置、reward 完整性、timestep 连续性和边界不跨 episode。
它输出：

- `datasets/boxing_rgb96_seed1.validation.json`
- `datasets/boxing_rgb96_seed1_train.validation.json`
- `datasets/boxing_rgb96_seed1_test.validation.json`
- `datasets/boxing_rgb96_seed1_videos/*.mp4`

报告包含总 transition/episode 数、每 checkpoint 的 transition/episode 数、
episode return 统计、reward/action histogram、termination/truncation 数量、图像
格式及数据集磁盘大小。

## 参考与版本

- [CleanRL `ppo_atari.py`](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_atari.py)
- [Arcade Learning Environment Boxing](https://ale.farama.org/environments/boxing/)
- [Gymnasium](https://github.com/Farama-Foundation/Gymnasium)
- [Minari dataset standards](https://minari.farama.org/main/content/dataset_standards/)

CleanRL 派生代码的归属说明见 `THIRD_PARTY_NOTICES.md`。

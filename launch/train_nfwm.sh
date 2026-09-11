#!/usr/bin/env bash
#SBATCH --job-name=nfwm-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=nfwm-train-%j.out
#SBATCH --error=nfwm-train-%j.err

set -euo pipefail

: "${TASK:?Set TASK to pusht, cube, reacher, tworoom, libero, teleport, or boxing}"
MODEL_CONFIG="${MODEL_CONFIG:-nfwm}"
case "$MODEL_CONFIG" in
  nfwm) ARCHITECTURE=gaussianreg8 ;;
  query_reader) ARCHITECTURE=queryreader8 ;;
  *) echo "Unsupported MODEL_CONFIG=$MODEL_CONFIG" >&2; exit 2 ;;
esac

NFWM_ROOT="${NFWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${NFWM_RUNTIME_ROOT:-$NFWM_ROOT/runtime}"
export NFWM_RUNTIME_ROOT="$RUNTIME_ROOT"
export STABLEWM_HOME="${STABLEWM_HOME:-$RUNTIME_ROOT/stable-wm}"
export LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-$STABLEWM_HOME}"
export WANDB_DIR="${WANDB_DIR:-$RUNTIME_ROOT/wandb}"
export HF_HOME="${HF_HOME:-$RUNTIME_ROOT/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$RUNTIME_ROOT/cache/xdg}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$RUNTIME_ROOT/cache/pip}"
export TMPDIR="${TMPDIR:-$RUNTIME_ROOT/tmp/${SLURM_JOB_ID:-local}}"
export WANDB_MODE="${WANDB_MODE:-online}"
export TORCH_MULTIPROCESSING_SHARING_STRATEGY=file_system
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export PYTHONPATH="$NFWM_ROOT/nfwm:${PYTHONPATH:-}"

case "$TASK" in
  pusht)
    DATA_CONFIG=pusht
    DATASET_REL="${DATASET_REL:-pusht_expert_train.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-25}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-true}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-false}"
    ;;
  cube)
    DATA_CONFIG=cube
    DATASET_REL="${DATASET_REL:-cube_single_expert.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-25}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-true}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-true}"
    ;;
  reacher)
    DATA_CONFIG=reacher
    DATASET_REL="${DATASET_REL:-reacher.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-25}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-true}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    INVERSE_WEIGHT="${INVERSE_WEIGHT:-30}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-true}"
    ;;
  tworoom)
    DATA_CONFIG=tworoom
    DATASET_REL="${DATASET_REL:-tworoom.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-25}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-true}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-true}"
    ;;
  libero)
    DATA_CONFIG=libero
    DATASET_REL="${DATASET_REL:-libero/libero_90_all_7d.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-100}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.08}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.08}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-true}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    VIZ_EVERY="${VIZ_EVERY:-5}"
    VIZ_FLIP="${VIZ_FLIP:-true}"
    ;;
  teleport)
    DATA_CONFIG=teleport
    DATASET_REL="${DATASET_REL:-teleport/tworoom_teleport_v5_exactgoal_train.h5}"
    MAX_EPOCHS="${MAX_EPOCHS:-150}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-false}"
    INVERSE_TARGET="${INVERSE_TARGET:-encoded_action}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-true}"
    ;;
  boxing)
    DATA_CONFIG=boxing
    MAX_EPOCHS="${MAX_EPOCHS:-50}"
    FRAMESKIP="${FRAMESKIP:-5}"
    INPUT_NOISE_STD="${INPUT_NOISE_STD:-0.05}"
    REGISTER_NOISE_STD="${REGISTER_NOISE_STD:-0.05}"
    FIXED_PRIOR_SIGMA="${FIXED_PRIOR_SIGMA:-false}"
    INVERSE_TARGET="${INVERSE_TARGET:-discrete_action}"
    VIZ_EVERY="${VIZ_EVERY:-1}"
    VIZ_FLIP="${VIZ_FLIP:-false}"
    ;;
  *)
    echo "Unsupported TASK=$TASK" >&2
    exit 2
    ;;
esac

DATA_OVERRIDES=()
if [[ "$TASK" == boxing ]]; then
  : "${TRAIN_DATASET_H5:?Set TRAIN_DATASET_H5 to the Boxing training HDF5 file}"
  : "${VALIDATION_DATASET_H5:?Set VALIDATION_DATASET_H5 to the Boxing validation HDF5 file}"
  test -f "$TRAIN_DATASET_H5"
  test -f "$VALIDATION_DATASET_H5"
  DATASET_PATH="$TRAIN_DATASET_H5"
  VALIDATION_DATASET_PATH="$VALIDATION_DATASET_H5"
  DATA_OVERRIDES+=(
    "data.dataset.path=$TRAIN_DATASET_H5"
    "data.dataset.validation_path=$VALIDATION_DATASET_H5"
  )
else
  DATASET_PATH="$LOCAL_DATASET_DIR/datasets/$DATASET_REL"
  if [[ -n "${DATASET_H5:-}" ]]; then
    test -f "$DATASET_H5"
    mkdir -p "$(dirname "$DATASET_PATH")"
    ln -sfn "$DATASET_H5" "$DATASET_PATH"
  elif [[ ! -f "$DATASET_PATH" ]]; then
    echo "Dataset not found: $DATASET_PATH" >&2
    echo "Set DATASET_H5 to the prepared HDF5 file." >&2
    exit 1
  fi
  VALIDATION_DATASET_PATH="$DATASET_PATH"
  DATA_OVERRIDES+=("data.dataset.name=$DATASET_REL")
fi

mkdir -p "$RUNTIME_ROOT/slurm_logs" "$RUNTIME_ROOT/hydra" \
  "$RUNTIME_ROOT/rollout_viz" "$WANDB_DIR" "$HF_HUB_CACHE" \
  "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$TMPDIR"

# Use the active Python by default; conda activation is opt-in.
if [[ -n "${CONDA_ENV:-}" ]]; then
  if [[ -z "${CONDA_ROOT:-}" ]]; then CONDA_ROOT="$(conda info --base)"; fi
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
fi

BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_WORKERS="${NUM_WORKERS:-6}"
INVERSE_WEIGHT="${INVERSE_WEIGHT:-0.1}"
if [[ "$MODEL_CONFIG" == query_reader ]]; then
  REGISTER_NOISE_STD=0.0
fi
RUN_ID="${RUN_ID:-nfwm_${TASK}_${ARCHITECTURE}_noise${INPUT_NOISE_STD//./p}_invdyn_${SLURM_JOB_ID:-local}}"

cd "$NFWM_ROOT/nfwm"
python train.py \
  --config-name=nfwm \
  model="$MODEL_CONFIG" \
  data="$DATA_CONFIG" \
  "${DATA_OVERRIDES[@]}" \
  data.dataset.frameskip="$FRAMESKIP" \
  trainer.max_epochs="$MAX_EPOCHS" \
  loader.batch_size="$BATCH_SIZE" \
  loader.num_workers="$NUM_WORKERS" \
  model.encoder.register_noise_std="$REGISTER_NOISE_STD" \
  loss.nfwm.noise_std="$INPUT_NOISE_STD" \
  loss.nfwm.fixed_prior_sigma_eq_1="$FIXED_PRIOR_SIGMA" \
  loss.nfwm.inverse_dynamics_weight="$INVERSE_WEIGHT" \
  loss.nfwm.inverse_dynamics_target="$INVERSE_TARGET" \
  rollout_viz.enabled="${ROLLOUT_VIZ_ENABLED:-true}" \
  rollout_viz.every_n_epochs="$VIZ_EVERY" \
  rollout_viz.dataset="$VALIDATION_DATASET_PATH" \
  rollout_viz.train_dataset="$DATASET_PATH" \
  rollout_viz.display_flip_vertical="$VIZ_FLIP" \
  output_model_name="$RUN_ID" \
  subdir="$RUN_ID" \
  wandb.enabled="${WANDB_ENABLED:-true}" \
  wandb.config.project="${WANDB_PROJECT:-nfwm}" \
  wandb.config.name="$RUN_ID" \
  wandb.config.id="$RUN_ID" \
  wandb.config.save_dir="$WANDB_DIR" \
  "$@"

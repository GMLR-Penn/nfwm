#!/usr/bin/env bash
#SBATCH --job-name=nfwm-stable
#SBATCH --partition=gu-compute
#SBATCH --qos=gu-med
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-stable-%j.out
#SBATCH --error=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-stable-%j.err

set -euo pipefail

export NFWM_ROOT="${NFWM_ROOT:-/home/lizijia/NFWM}"
export STABLEWM_HOME="${STABLEWM_HOME:-$NFWM_ROOT/.cache/stable-wm}"
export LOCAL_DATASET_DIR="$STABLEWM_HOME"
export HF_HOME="${HF_HOME:-$NFWM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$NFWM_ROOT/.cache/xdg}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$NFWM_ROOT/.cache/pip}"
export WANDB_DIR="${WANDB_DIR:-$NFWM_ROOT/.cache/wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export SDL_VIDEODRIVER=dummy
export MUJOCO_GL=egl
export PYTHONPATH="$NFWM_ROOT/nfwm:${PYTHONPATH:-}"

mkdir -p \
  "$STABLEWM_HOME/datasets" \
  "$HF_HOME" \
  "$HF_HUB_CACHE" \
  "$TRANSFORMERS_CACHE" \
  "$XDG_CACHE_HOME" \
  "$PIP_CACHE_DIR" \
  "$WANDB_DIR" \
  "$NFWM_ROOT/.cache/slurm_logs"

prepare_dataset() {
  local name="$1"
  local source="${2:-}"
  local target="$STABLEWM_HOME/datasets/${name}.h5"
  if [[ -f "$target" && ! -L "$target" ]]; then
    return
  fi
  if [[ -n "$source" && -f "$source" ]]; then
    rm -f "$target"
    cp -L --reflink=auto "$source" "$target" 2>/dev/null || cp -L "$source" "$target"
    return
  fi
  echo "Missing local dataset: $target" >&2
  echo "Set ${name^^}_H5 to import it into NFWM cache." >&2
  exit 1
}

prepare_dataset "pusht_expert_train" "${PUSHT_EXPERT_TRAIN_H5:-${PUSHT_TRAIN_H5:-}}"
prepare_dataset "pusht_expert_val" "${PUSHT_EXPERT_VAL_H5:-${PUSHT_VAL_H5:-}}"

source /home/lizijia/miniconda3/etc/profile.d/conda.sh
conda activate jepa-wms

BATCH_SIZE="${BATCH_SIZE:-128}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
NUM_WORKERS="${NUM_WORKERS:-0}"
JOB_ID="${SLURM_JOB_ID:-$(date +%Y%m%d%H%M%S)}"
RUN_ID="${RUN_ID:-nfwm_stable_logdet01_noise003_bs${BATCH_SIZE}_${JOB_ID}}"
WANDB_ENABLED="${WANDB_ENABLED:-true}"
WANDB_PROJECT="${WANDB_PROJECT:-nfwm}"
WANDB_ENTITY="${WANDB_ENTITY:-null}"

cd "$NFWM_ROOT/nfwm"

python - <<'PY'
import torch

torch.set_float32_matmul_precision("high")
print("cuda_available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("cuda_device:", torch.cuda.get_device_name(0), flush=True)
PY

python train.py \
  --config-name=nfwm \
  data.dataset.name=pusht_expert_train.h5 \
  loader.batch_size="$BATCH_SIZE" \
  loader.num_workers="$NUM_WORKERS" \
  trainer.devices=1 \
  trainer.max_epochs="$MAX_EPOCHS" \
  output_model_name="$RUN_ID" \
  subdir="$RUN_ID" \
  wandb.enabled="$WANDB_ENABLED" \
  wandb.config.project="$WANDB_PROJECT" \
  wandb.config.entity="$WANDB_ENTITY" \
  wandb.config.name="$RUN_ID" \
  wandb.config.id="$RUN_ID" \
  wandb.config.save_dir="$WANDB_DIR" \
  "$@"

#!/usr/bin/env bash
#SBATCH --job-name=nfwm-cem
#SBATCH --partition=gu-compute
#SBATCH --qos=gu-med
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --output=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-cem-%j.out
#SBATCH --error=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-cem-%j.err

set -euo pipefail

export NFWM_ROOT="${NFWM_ROOT:-/home/lizijia/NFWM}"
export STABLEWM_HOME="${STABLEWM_HOME:-$NFWM_ROOT/.cache/stable-wm}"
export LOCAL_DATASET_DIR="$STABLEWM_HOME"
export HF_HOME="${HF_HOME:-$NFWM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$NFWM_ROOT/.cache/xdg}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$NFWM_ROOT/.cache/pip}"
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

DATASET_NAME="${DATASET_NAME:-pusht_expert_val}"
prepare_dataset "$DATASET_NAME" "${PUSHT_EXPERT_VAL_H5:-${PUSHT_VAL_H5:-}}"

if [[ -z "${POLICIES:-}" ]]; then
  echo "POLICIES must be a comma-separated list like run_id/weights_epoch_31.pt" >&2
  exit 1
fi

source /home/lizijia/miniconda3/etc/profile.d/conda.sh
conda activate jepa-wms

NUM_EVAL="${NUM_EVAL:-50}"
EVAL_BUDGET="${EVAL_BUDGET:-50}"
GOAL_OFFSET_STEPS="${GOAL_OFFSET_STEPS:-25}"
SAVE_IMAGINATION="${SAVE_IMAGINATION:-true}"
PLAN_HORIZON=5
RECEDING_HORIZON=5
ACTION_BLOCK=5
CEM_NUM_SAMPLES=300
CEM_N_STEPS=30
CEM_TOPK=30
CEM_VAR_SCALE="${CEM_VAR_SCALE:-1.0}"

cd "$NFWM_ROOT/nfwm"

python - <<'PY'
import torch

torch.set_float32_matmul_precision("high")
print("cuda_available:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("cuda_device:", torch.cuda.get_device_name(0), flush=True)
PY

IFS=',' read -r -a POLICIES_TO_EVAL <<< "$POLICIES"

run_eval() {
  local policy="$1"
  local run_name="${policy%%/*}"
  local epoch_name
  epoch_name="$(basename "$policy" .pt)"
  local job_id="${SLURM_JOB_ID:-local}"
  local output_file="pusht_nfwm_${run_name}_${epoch_name}_cem300_30_30_${job_id}.txt"

  echo "==== NFWM CEM eval ===="
  echo "policy: ${policy}"
  echo "dataset: ${DATASET_NAME}"
  echo "cem samples/steps/topk: ${CEM_NUM_SAMPLES}/${CEM_N_STEPS}/${CEM_TOPK}"

  python eval.py \
    --config-name=pusht_nfwm \
    solver=cem \
    cache_dir="$STABLEWM_HOME" \
    policy="$policy" \
    eval.dataset_name="$DATASET_NAME" \
    eval.num_eval="$NUM_EVAL" \
    eval.eval_budget="$EVAL_BUDGET" \
    eval.goal_offset_steps="$GOAL_OFFSET_STEPS" \
    eval.save_imagination="$SAVE_IMAGINATION" \
    plan_config.horizon="$PLAN_HORIZON" \
    plan_config.receding_horizon="$RECEDING_HORIZON" \
    plan_config.action_block="$ACTION_BLOCK" \
    solver.num_samples="$CEM_NUM_SAMPLES" \
    solver.n_steps="$CEM_N_STEPS" \
    solver.topk="$CEM_TOPK" \
    solver.var_scale="$CEM_VAR_SCALE" \
    output.filename="$output_file"
}

for policy in "${POLICIES_TO_EVAL[@]}"; do
  run_eval "$policy"
done

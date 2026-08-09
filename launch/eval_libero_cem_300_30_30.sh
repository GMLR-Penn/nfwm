#!/usr/bin/env bash
#SBATCH --job-name=nfwm-libero-cem
#SBATCH --partition=gu-compute
#SBATCH --qos=gu-med
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=7-00:00:00
#SBATCH --output=/scratch/tmp/zijia/NFWM/runtime/slurm_logs/nfwm-libero-cem-%j.out
#SBATCH --error=/scratch/tmp/zijia/NFWM/runtime/slurm_logs/nfwm-libero-cem-%j.err

set -euo pipefail

: "${CHECKPOINT:?Set CHECKPOINT to weights_epoch_N.pt}"
: "${MANIFEST:?Set MANIFEST to the intermediate-goal evaluation manifest}"
: "${ACTION_STATS_H5:?Set ACTION_STATS_H5 to the prepared training dataset}"

NFWM_ROOT="${NFWM_ROOT:-/home/lizijia/NFWM}"
RUNTIME_ROOT="${NFWM_RUNTIME_ROOT:-/scratch/tmp/${USER}/NFWM/runtime}"
LIBERO_ROOT="${LIBERO_ROOT:-/scratch/tmp/${USER}/NFWM/libero}"
LIBERO_ENV="${LIBERO_ENV:-$LIBERO_ROOT/envs/libero-jepa-wms}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUNTIME_ROOT/evaluations/libero_${SLURM_JOB_ID:-local}}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="${LIBERO_SOURCE:+$LIBERO_SOURCE:}$NFWM_ROOT/nfwm:${PYTHONPATH:-}"
mkdir -p "$RUNTIME_ROOT/slurm_logs" "$OUTPUT_DIR"

test -x "$LIBERO_ENV/bin/python"
cd "$NFWM_ROOT/nfwm"

"$LIBERO_ENV/bin/python" eval_libero.py \
  --checkpoint "$CHECKPOINT" \
  --manifest "$MANIFEST" \
  --action-stats-dataset "$ACTION_STATS_H5" \
  --output-dir "$OUTPUT_DIR" \
  --plan-horizon 5 \
  --action-block 5 \
  --receding-horizon 1 \
  --cem-num-samples 300 \
  --cem-n-steps 30 \
  --cem-topk 30 \
  --rollout-mode "${ROLLOUT_MODE:-sample}" \
  --cost-mode "${COST_MODE:-all_tokens}" \
  --eval-register-noise \
  --eval-input-noise-std "${EVAL_INPUT_NOISE_STD:-0.08}" \
  "${@}"

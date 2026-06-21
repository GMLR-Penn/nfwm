#!/usr/bin/env bash
#SBATCH --job-name=nfwm-invdyn
#SBATCH --partition=gu-compute
#SBATCH --qos=gu-med
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-invdyn-%j.out
#SBATCH --error=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-invdyn-%j.err

set -euo pipefail

export NFWM_ROOT="${NFWM_ROOT:-/home/lizijia/NFWM}"
BATCH_SIZE="${BATCH_SIZE:-128}"
JOB_ID="${SLURM_JOB_ID:-$(date +%Y%m%d%H%M%S)}"
export RUN_ID="${RUN_ID:-nfwm_stable_invdyn_gt_flatdelta_logdet01_noise003_bs${BATCH_SIZE}_${JOB_ID}}"

exec bash "$NFWM_ROOT/launch/train_stable.sh" \
  model.inverse_dynamics_enabled=true \
  model.inverse_dynamics_pool=flatten \
  model.inverse_dynamics_input_mode=delta \
  model.inverse_dynamics_hidden_dim=256 \
  model.inverse_dynamics_action_dim=192 \
  model.inverse_dynamics_dropout=0.0 \
  loss.nfwm.inverse_dynamics_weight="${INVERSE_DYNAMICS_WEIGHT:-0.01}"

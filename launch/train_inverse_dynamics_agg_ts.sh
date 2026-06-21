#!/usr/bin/env bash
#SBATCH --job-name=nfwm-inv-ts
#SBATCH --partition=gu-compute
#SBATCH --qos=gu-med
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=7-00:00:00
#SBATCH --output=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-inv-ts-%j.out
#SBATCH --error=/home/lizijia/NFWM/.cache/slurm_logs/nfwm-inv-ts-%j.err

set -euo pipefail

export NFWM_ROOT="${NFWM_ROOT:-/home/lizijia/NFWM}"
BATCH_SIZE="${BATCH_SIZE:-128}"
JOB_ID="${SLURM_JOB_ID:-$(date +%Y%m%d%H%M%S)}"
export RUN_ID="${RUN_ID:-nfwm_stable_invdyn_gt_aggts_logdet01_noise003_bs${BATCH_SIZE}_${JOB_ID}}"

exec bash "$NFWM_ROOT/launch/train_stable.sh" \
  model.inverse_dynamics_enabled=true \
  model.inverse_dynamics_pool=flatten \
  model.inverse_dynamics_input_mode=delta \
  model.inverse_dynamics_hidden_dim=256 \
  model.inverse_dynamics_action_dim=192 \
  model.inverse_dynamics_dropout=0.0 \
  model.temporal_agg_enabled=true \
  model.temporal_agg_hidden_dim=512 \
  model.temporal_agg_output_dim=128 \
  model.temporal_agg_dropout=0.0 \
  loss.nfwm.inverse_dynamics_weight="${INVERSE_DYNAMICS_WEIGHT:-0.01}" \
  loss.nfwm.temporal_straightening_weight="${TEMPORAL_STRAIGHTENING_WEIGHT:-0.01}"

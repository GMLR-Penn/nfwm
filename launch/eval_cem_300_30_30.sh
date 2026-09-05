#!/usr/bin/env bash
#SBATCH --job-name=nfwm-cem
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=7-00:00:00
#SBATCH --output=nfwm-cem-%j.out
#SBATCH --error=nfwm-cem-%j.err

set -euo pipefail

: "${TASK:?Set TASK to pusht, cube, reacher, tworoom, or teleport}"
: "${RUN_ID:?Set RUN_ID to a checkpoint directory name}"

NFWM_ROOT="${NFWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
RUNTIME_ROOT="${NFWM_RUNTIME_ROOT:-$NFWM_ROOT/runtime}"
export NFWM_RUNTIME_ROOT="$RUNTIME_ROOT"
export STABLEWM_HOME="${STABLEWM_HOME:-$RUNTIME_ROOT/stable-wm}"
export LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-$STABLEWM_HOME}"
export PYTHONPATH="$NFWM_ROOT/nfwm:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export SDL_VIDEODRIVER=dummy
export PYTHONUNBUFFERED=1

case "$TASK" in
  pusht)
    EVAL_TASK=pusht
    DATASET_NAME="${DATASET_NAME:-pusht_expert_val}"
    PROCESSOR_DATASET_NAME="${PROCESSOR_DATASET_NAME:-pusht_expert_train}"
    ACTION_BLOCK="${ACTION_BLOCK:-5}"
    PLAN_HORIZON="${PLAN_HORIZON:-5}"
    RECEDING_HORIZON="${RECEDING_HORIZON:-5}"
    GOAL_OFFSET="${GOAL_OFFSET:-25}"
    EVAL_BUDGET="${EVAL_BUDGET:-50}"
    ;;
  cube)
    EVAL_TASK=cube
    DATASET_NAME="${DATASET_NAME:-cube_single_expert}"
    PROCESSOR_DATASET_NAME="${PROCESSOR_DATASET_NAME:-$DATASET_NAME}"
    ACTION_BLOCK="${ACTION_BLOCK:-5}"
    PLAN_HORIZON="${PLAN_HORIZON:-5}"
    RECEDING_HORIZON="${RECEDING_HORIZON:-5}"
    GOAL_OFFSET="${GOAL_OFFSET:-25}"
    EVAL_BUDGET="${EVAL_BUDGET:-50}"
    ;;
  reacher)
    EVAL_TASK=reacher
    DATASET_NAME="${DATASET_NAME:-reacher}"
    PROCESSOR_DATASET_NAME="${PROCESSOR_DATASET_NAME:-$DATASET_NAME}"
    ACTION_BLOCK="${ACTION_BLOCK:-5}"
    PLAN_HORIZON="${PLAN_HORIZON:-5}"
    RECEDING_HORIZON="${RECEDING_HORIZON:-5}"
    GOAL_OFFSET="${GOAL_OFFSET:-25}"
    EVAL_BUDGET="${EVAL_BUDGET:-50}"
    ;;
  tworoom)
    EVAL_TASK=tworoom
    DATASET_NAME="${DATASET_NAME:-tworoom}"
    PROCESSOR_DATASET_NAME="${PROCESSOR_DATASET_NAME:-$DATASET_NAME}"
    ACTION_BLOCK="${ACTION_BLOCK:-5}"
    PLAN_HORIZON="${PLAN_HORIZON:-5}"
    RECEDING_HORIZON="${RECEDING_HORIZON:-5}"
    GOAL_OFFSET="${GOAL_OFFSET:-25}"
    EVAL_BUDGET="${EVAL_BUDGET:-50}"
    ;;
  teleport)
    EVAL_TASK=tworoom_teleport
    DATASET_NAME="${DATASET_NAME:-teleport/tworoom_teleport_v5_exactgoal_eval}"
    PROCESSOR_DATASET_NAME="${PROCESSOR_DATASET_NAME:-teleport/tworoom_teleport_v5_exactgoal_train}"
    ACTION_BLOCK="${ACTION_BLOCK:-5}"
    PLAN_HORIZON="${PLAN_HORIZON:-5}"
    RECEDING_HORIZON="${RECEDING_HORIZON:-5}"
    GOAL_OFFSET="${GOAL_OFFSET:-25}"
    EVAL_BUDGET="${EVAL_BUDGET:-25}"
    ;;
  *)
    echo "CEM environment evaluation is not provided for TASK=$TASK" >&2
    exit 2
    ;;
esac

mkdir -p "$RUNTIME_ROOT/slurm_logs" "$RUNTIME_ROOT/evaluations"
# Use the active Python by default; conda activation is opt-in.
if [[ -n "${CONDA_ENV:-}" ]]; then
  if [[ -z "${CONDA_ROOT:-}" ]]; then CONDA_ROOT="$(conda info --base)"; fi
  source "$CONDA_ROOT/etc/profile.d/conda.sh"
  conda activate "$CONDA_ENV"
fi

OUTPUT_DIR="${OUTPUT_DIR:-$RUNTIME_ROOT/evaluations/${RUN_ID}_${TASK}_cem300_30_30}"
LABEL="${LABEL:-NFWM}"
EXTRA_ARGS=()
if [[ -n "${EVAL_ROWS_FILE:-}" ]]; then
  EXTRA_ARGS+=(--eval-rows-file "$EVAL_ROWS_FILE")
fi

cd "$NFWM_ROOT/nfwm"
python eval.py \
  --task "$EVAL_TASK" \
  --cache-dir "$STABLEWM_HOME" \
  --run-id "$RUN_ID" \
  --label "$LABEL" \
  --output-dir "$OUTPUT_DIR" \
  --epochs "${EPOCHS:-all}" \
  --dataset-name "$DATASET_NAME" \
  --processor-dataset-name "$PROCESSOR_DATASET_NAME" \
  --num-eval "${NUM_EVAL:-50}" \
  --seed "${SEED:-42}" \
  --goal-offset-steps "$GOAL_OFFSET" \
  --eval-budget "$EVAL_BUDGET" \
  --plan-horizon "$PLAN_HORIZON" \
  --receding-horizon "$RECEDING_HORIZON" \
  --action-block "$ACTION_BLOCK" \
  --cem-num-samples 300 \
  --cem-n-steps 30 \
  --cem-topk 30 \
  --cem-batch-size "${CEM_BATCH_SIZE:-1}" \
  --cost-particles "${COST_PARTICLES:-1}" \
  --cost-mode "${COST_MODE:-all_tokens}" \
  --rollout-mode "${ROLLOUT_MODE:-sample}" \
  "${EXTRA_ARGS[@]}"

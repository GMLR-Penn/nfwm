#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
PYTHON="${PYTHON:-${ROOT}/.venv/bin/python}"
SEED="${SEED:-1}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-10000000}"
TRANSITIONS_PER_CHECKPOINT="${TRANSITIONS_PER_CHECKPOINT:-100000}"
NUM_ENVS="${NUM_ENVS:-32}"
RUN_DIR="${RUN_DIR:-${ROOT}/artifacts/boxing_ppo_seed${SEED}}"
DATASET="${DATASET:-${ROOT}/datasets/boxing_rgb96_seed${SEED}.h5}"

"${PYTHON}" "${ROOT}/smoke_test.py"
"${PYTHON}" "${ROOT}/train_ppo.py" \
  --output-dir "${RUN_DIR}" \
  --seed "${SEED}" \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --num-envs "${NUM_ENVS}" \
  --async-vector-env
"${PYTHON}" "${ROOT}/collect_dataset.py" \
  --checkpoint-manifest "${RUN_DIR}/checkpoint_manifest.json" \
  --output "${DATASET}" \
  --transitions-per-checkpoint "${TRANSITIONS_PER_CHECKPOINT}"
"${PYTHON}" "${ROOT}/validate_dataset.py" --dataset "${DATASET}"
"${PYTHON}" "${ROOT}/split_dataset.py" \
  --source "${DATASET}" \
  --train-output "${DATASET%.h5}_train.h5" \
  --test-output "${DATASET%.h5}_test.h5" \
  --manifest "${DATASET%.h5}_splits.json"
"${PYTHON}" "${ROOT}/validate_dataset.py" \
  --dataset "${DATASET%.h5}_train.h5" --num-videos 0
"${PYTHON}" "${ROOT}/validate_dataset.py" \
  --dataset "${DATASET%.h5}_test.h5" --num-videos 0

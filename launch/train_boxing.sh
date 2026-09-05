#!/usr/bin/env bash
# Portable single-process WM training; activate your Python environment first.
set -euo pipefail
: "${MODEL:?Set MODEL=nfwm, lewm, or smwm}"
: "${TRAIN_H5:?Set TRAIN_H5 to the downloaded training split}"
: "${VAL_H5:?Set VAL_H5 to the downloaded validation split}"
NFWM_ROOT="${NFWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
TRAIN_H5="$(realpath -e -- "$TRAIN_H5")"
VAL_H5="$(realpath -e -- "$VAL_H5")"
export RUNS_ROOT="$(realpath -m -- "${RUNS_ROOT:-$NFWM_ROOT/runtime/boxing}")"
export STABLEWM_HOME="${STABLEWM_HOME:-$RUNS_ROOT}"
export LOCAL_DATASET_DIR="${LOCAL_DATASET_DIR:-$RUNS_ROOT}"
export NFWM_RUNTIME_ROOT="${NFWM_RUNTIME_ROOT:-$RUNS_ROOT/runtime}"
export WANDB_DIR="${WANDB_DIR:-$RUNS_ROOT/wandb}"
export PYTHONUNBUFFERED=1
mkdir -p "$RUNS_ROOT" "$STABLEWM_HOME" "$NFWM_RUNTIME_ROOT" "$WANDB_DIR"
RUN_ID="${RUN_ID:-${MODEL}_boxing}"
case "$MODEL" in
  nfwm) MODEL_DIR="$NFWM_ROOT/nfwm"; CONFIG_ARGS=(--config-name=nfwm data=boxing) ;;
  lewm) MODEL_DIR="$NFWM_ROOT/models/lewm"; CONFIG_ARGS=(--config-name=lewm data=boxing) ;;
  smwm) MODEL_DIR="$NFWM_ROOT/models/smwm"; CONFIG_ARGS=(--config-path=config/train --config-name=boxing) ;;
  *) echo "Unknown MODEL=$MODEL" >&2; exit 2 ;;
esac
cd "$MODEL_DIR"
exec "${PYTHON:-python}" train.py "${CONFIG_ARGS[@]}" \
  "data.dataset.path=$TRAIN_H5" "data.dataset.validation_path=$VAL_H5" \
  "subdir=$RUN_ID" "output_model_name=$RUN_ID" \
  "trainer.max_epochs=${MAX_EPOCHS:-50}" wandb.enabled=false "$@"

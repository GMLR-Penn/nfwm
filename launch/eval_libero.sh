#!/usr/bin/env bash
set -euo pipefail
ROOT="${NFWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
exec "${PYTHON:-python}" -m world_models evaluate --task libero --model "${MODEL:-nfwm}" \
  --data-root "${NFWM_DATA_ROOT:-artifacts}" \
  --output "${OUTPUT:-outputs/libero_${MODEL:-nfwm}.json}" "$@"

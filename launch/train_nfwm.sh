#!/usr/bin/env bash
set -euo pipefail
: "${TASK:?Set TASK=pusht, cube, reacher, tworoom, teleport, or libero}"
ROOT="${NFWM_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ROOT"
exec "${PYTHON:-python}" -m world_models train --task "$TASK" --model "${MODEL:-nfwm}" \
  --data-root "${NFWM_DATA_ROOT:-artifacts}" \
  --output "${OUTPUT:-outputs/${TASK}_${MODEL:-nfwm}}" "$@"

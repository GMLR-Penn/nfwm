#!/usr/bin/env bash
set -euo pipefail
# Same portable YAML-based CLI as every other environment; no cluster paths.
exec "${PYTHON:-python}" -m world_models train --task boxing "$@"

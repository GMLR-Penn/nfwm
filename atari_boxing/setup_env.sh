#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_PYTHON="${BASE_PYTHON:-python3}"
VENV="${VENV:-${ROOT}/.venv}"

if [[ ! -x "${VENV}/bin/python" ]]; then
  "${BASE_PYTHON}" -m venv --system-site-packages "${VENV}"
fi
"${VENV}/bin/python" -m pip install --upgrade pip
"${VENV}/bin/python" -m pip install -r "${ROOT}/requirements.txt" -e "${ROOT}"
"${VENV}/bin/python" -m pip freeze > "${ROOT}/runtime_requirements_frozen.txt"
echo "Environment ready: ${VENV}"

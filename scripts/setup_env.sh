#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONNOUSERSITE=1
PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="${VENV_DIR:-.venv}"
CUDA_WHEEL="${CUDA_WHEEL:-cu124}"
"${PYTHON_BIN}" -c 'import sys; assert sys.version_info[:2] == (3, 10), "Use Python 3.10 for this pinned environment"'
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
PY="${VENV_DIR}/bin/python"
"${PY}" -m pip install --upgrade pip
"${PY}" -m pip install torch==2.6.0 torchvision==0.21.0 --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL}"
"${PY}" -m pip install -c requirements-lock.txt -r requirements.txt -r requirements-data.txt -r requirements-eval.txt
"${PY}" -m pip check
"${PY}" scripts/check_environment.py
echo "Activate with: source ${VENV_DIR}/bin/activate"

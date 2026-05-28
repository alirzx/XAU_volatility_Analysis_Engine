#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$(pwd)}"

if [ -f ".env" ]; then
  set -a
  . ./.env
  set +a
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
if [ -x "venv/Scripts/python.exe" ]; then
  PYTHON_BIN="venv/Scripts/python.exe"
elif [ -x "venv/bin/python" ]; then
  PYTHON_BIN="venv/bin/python"
fi

exec "$PYTHON_BIN" -m src.api

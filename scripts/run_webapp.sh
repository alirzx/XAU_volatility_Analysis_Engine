#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$(pwd)}"

if [ -f ".env" ]; then
  set -a
  . ./.env
  set +a
fi

STREAMLIT_BIN="${STREAMLIT_BIN:-streamlit}"
if [ -x "venv/Scripts/streamlit.exe" ]; then
  STREAMLIT_BIN="venv/Scripts/streamlit.exe"
elif [ -x "venv/bin/streamlit" ]; then
  STREAMLIT_BIN="venv/bin/streamlit"
fi

exec "$STREAMLIT_BIN" run src/webapp/app.py \
  --server.address "${XAU_WEBAPP_HOST:-0.0.0.0}" \
  --server.port "${XAU_WEBAPP_PORT:-8501}"

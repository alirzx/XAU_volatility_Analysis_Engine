#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$(pwd)}"

STREAMLIT_BIN="${STREAMLIT_BIN:-streamlit}"
if [ -x "venv/Scripts/streamlit.exe" ]; then
  STREAMLIT_BIN="venv/Scripts/streamlit.exe"
elif [ -x "venv/bin/streamlit" ]; then
  STREAMLIT_BIN="venv/bin/streamlit"
fi

exec "$STREAMLIT_BIN" run src/webapp/app.py

#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
  echo "[1/2] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
fi

echo "[1/2] Ensuring v2.0 dependencies are installed..."
.venv/bin/pip install -q -r requirements.txt

echo "[2/2] Launching Geotom DRP Localhost Studio v2.0 at http://localhost:8501 ..."
exec .venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0

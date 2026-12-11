#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -d ".venv" ]; then
  echo "[1/2] Membuat virtual environment Python (.venv)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "[2/2] Menjalankan Geotom DRP Localhost Studio di http://localhost:8501 ..."
exec .venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0

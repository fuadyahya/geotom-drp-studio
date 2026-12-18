#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Geotom DRP Localhost Studio — Launcher
# Starts the Streamlit studio at http://localhost:8501 using the local .venv.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x "./.venv/bin/streamlit" ]; then
  echo "[ERROR] Virtual environment (.venv/bin/streamlit) belum ditemukan."
  echo "Silakan jalankan instalasi terlebih dahulu dengan perintah:"
  echo "  bash setup.sh"
  exit 1
fi

echo "Menjalankan Geotom DRP Localhost Studio di http://localhost:8501 ..."
exec ./.venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0

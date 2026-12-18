#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Geotom DRP Localhost Studio — One-Command WSL2 (Ubuntu) Bootstrap & Launcher
# Usage:
#   git clone https://github.com/fuadyahya/geotom-drp-studio.git geotom_studio \
#     && cd geotom_studio && bash setup.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================================="
echo "  Geotom DRP Localhost Studio — Automated WSL2 Setup & Launch"
echo "=================================================================="

# ------------------------------------------------------------------------------
# [1/4] Update APT & Install System Dependencies
# ------------------------------------------------------------------------------
echo ""
echo "[1/4] Checking & installing WSL2 system dependencies..."

APT_PKGS=(
  python3-venv
  python3-pip
  gfortran
  openmpi-bin
  libopenmpi-dev
  g++
  cmake
  make
  git
  libtbb-dev
)

MISSING_PKGS=()
for pkg in "${APT_PKGS[@]}"; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    MISSING_PKGS+=("$pkg")
  fi
done

if [ ${#MISSING_PKGS[@]} -gt 0 ]; then
  echo "  -> Installing missing packages: ${MISSING_PKGS[*]}"
  if command -v sudo >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y "${MISSING_PKGS[@]}"
  else
    apt-get update -qq
    apt-get install -y "${MISSING_PKGS[@]}"
  fi
else
  echo "  -> All required system dependencies are already installed."
fi

# ------------------------------------------------------------------------------
# [2/4] Prepare Local solvers/ (amodel.f, elas3d_mpi.f & Palabos)
# ------------------------------------------------------------------------------
echo ""
echo "[2/4] Preparing local solvers/ directory..."
mkdir -p "$SCRIPT_DIR/solvers"

for tpl in amodel.f elas3d_mpi.f; do
  if [ -f "$SCRIPT_DIR/solvers/$tpl" ]; then
    echo "  -> [OK] Found bundled Fortran template: solvers/$tpl"
  else
    echo "  -> [WARN] solvers/$tpl not found. You can browse a custom template in Solver Settings."
  fi
done

PALABOS_BIN=""
PALABOS_CANDIDATES=(
  "$SCRIPT_DIR/solvers/permeability"
  "$SCRIPT_DIR/solvers/palabos/examples/showCases/permeability/permeability"
  "$SCRIPT_DIR/solvers/palabos/examples/tutorial/permeability/permeability"
  "$HOME/palabos/examples/showCases/permeability/permeability"
  "$HOME/palabos/examples/tutorial/permeability/permeability"
)

for cand in "${PALABOS_CANDIDATES[@]}"; do
  if [ -f "$cand" ] && [ -x "$cand" ]; then
    PALABOS_BIN="$cand"
    break
  fi
done

if [ -n "$PALABOS_BIN" ]; then
  echo "  -> [OK] Existing Palabos permeability binary ready: $PALABOS_BIN"
else
  PALABOS_SRC="$SCRIPT_DIR/solvers/palabos"
  if [ ! -d "$PALABOS_SRC" ]; then
    echo "  -> Cloning Palabos into local solvers/palabos..."
    git clone --depth 1 https://gitlab.com/unigespc/palabos.git "$PALABOS_SRC"
  else
    echo "  -> Using existing source at $PALABOS_SRC"
  fi

  PERM_DIR=""
  if [ -d "$PALABOS_SRC/examples/showCases/permeability" ]; then
    PERM_DIR="$PALABOS_SRC/examples/showCases/permeability"
  elif [ -d "$PALABOS_SRC/examples/tutorial/permeability" ]; then
    PERM_DIR="$PALABOS_SRC/examples/tutorial/permeability"
  fi

  if [ -z "$PERM_DIR" ]; then
    echo "  -> [ERROR] Permeability example folder not found inside $PALABOS_SRC."
    exit 1
  fi

  echo "  -> Building Palabos permeability in $PERM_DIR using $(nproc) CPU cores..."
  if [ -f "$PERM_DIR/Makefile" ]; then
    (cd "$PERM_DIR" && make -j"$(nproc)")
  elif [ -f "$PERM_DIR/CMakeLists.txt" ]; then
    mkdir -p "$PERM_DIR/build"
    (cd "$PERM_DIR/build" && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j"$(nproc)")
  else
    echo "  -> [ERROR] Neither Makefile nor CMakeLists.txt found in $PERM_DIR."
    exit 1
  fi

  if [ -x "$PERM_DIR/permeability" ]; then
    PALABOS_BIN="$PERM_DIR/permeability"
  elif [ -x "$PERM_DIR/build/permeability" ]; then
    PALABOS_BIN="$PERM_DIR/build/permeability"
  fi

  if [ -n "$PALABOS_BIN" ]; then
    echo "  -> [OK] Palabos built successfully: $PALABOS_BIN"
  else
    echo "  -> [ERROR] Palabos build finished but 'permeability' executable was not found."
    exit 1
  fi
fi

# ------------------------------------------------------------------------------
# [3/4] Create Python Virtual Environment (.venv) & Install requirements.txt
# ------------------------------------------------------------------------------
echo ""
echo "[3/4] Setting up Python virtual environment (.venv) & installing packages..."

if [ ! -d "$SCRIPT_DIR/.venv" ]; then
  python3 -m venv "$SCRIPT_DIR/.venv"
fi
"$SCRIPT_DIR/.venv/bin/pip" install --upgrade pip -q
"$SCRIPT_DIR/.venv/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"

# ------------------------------------------------------------------------------
# [4/4] Launch Geotom DRP Localhost Studio
# ------------------------------------------------------------------------------
echo ""
echo "=================================================================="
echo "  Setup complete! Launching Geotom DRP Localhost Studio..."
echo "  Open in your browser: http://localhost:8501"
echo "  Solvers directory   : $SCRIPT_DIR/solvers/"
echo "  Palabos binary      : $PALABOS_BIN"
echo "=================================================================="
echo ""

exec ./.venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0

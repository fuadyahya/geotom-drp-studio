#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Geotom DRP Localhost Studio — 1-Command WSL2 Auto-Setup & Palabos Installer
# Installs:
#   1. WSL2 system packages (gfortran, OpenMPI, CMake, TBB, build-essential, Python)
#   2. Python dependencies from requirements.txt (both .venv and user environment)
#   3. Palabos 3D Lattice Boltzmann `permeability` solver (git clone + compile)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=================================================================="
echo "  Geotom DRP Localhost Studio — WSL2 1-Command Setup"
echo "=================================================================="

# ------------------------------------------------------------------------------
# [1/3] System Packages (WSL2 Ubuntu / Debian)
# ------------------------------------------------------------------------------
echo ""
echo "[1/3] Checking & installing required WSL2 system packages..."

REQUIRED_PKGS=(
  gfortran
  openmpi-bin
  libopenmpi-dev
  libtbb-dev
  git
  build-essential
  cmake
  python3-pip
  python3-venv
)

MISSING_PKGS=()
for pkg in "${REQUIRED_PKGS[@]}"; do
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
  echo "  -> All required system packages are already installed."
fi

# ------------------------------------------------------------------------------
# [2/3] Python Dependencies (requirements.txt)
# ------------------------------------------------------------------------------
echo ""
echo "[2/3] Installing Python dependencies from requirements.txt..."

if [ ! -d ".venv" ]; then
  echo "  -> Creating local virtual environment (.venv)..."
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip -q
.venv/bin/pip install -r requirements.txt

# Also ensure `streamlit` is callable directly via `streamlit run app.py`
if ! command -v streamlit >/dev/null 2>&1; then
  echo "  -> Installing requirements into user Python environment for direct 'streamlit run app.py'..."
  python3 -m pip install --user -r requirements.txt 2>/dev/null \
    || python3 -m pip install --user --break-system-packages -r requirements.txt \
    || true
  export PATH="$HOME/.local/bin:$PATH"
fi

# ------------------------------------------------------------------------------
# [3/3] Palabos 3D Permeability Solver Auto-Check, Clone & Compile
# ------------------------------------------------------------------------------
echo ""
echo "[3/3] Checking Palabos 3D permeability solver..."

EXISTING_PALABOS=""
PALABOS_CANDIDATES=(
  "$HOME/palabos/examples/showCases/permeability/permeability"
  "$HOME/palabos/examples/tutorial/permeability/permeability"
  "$SCRIPT_DIR/solvers/palabos/examples/showCases/permeability/permeability"
  "$SCRIPT_DIR/solvers/palabos/examples/tutorial/permeability/permeability"
)

for cand in "${PALABOS_CANDIDATES[@]}"; do
  if [ -f "$cand" ] && [ -x "$cand" ]; then
    EXISTING_PALABOS="$cand"
    break
  fi
done

if [ -n "$EXISTING_PALABOS" ]; then
  echo "  -> Palabos binary already ready: $EXISTING_PALABOS"
else
  PALABOS_DIR="$HOME/palabos"
  if [ ! -d "$PALABOS_DIR" ]; then
    echo "  -> Cloning Palabos (shallow) to $PALABOS_DIR..."
    git clone --depth 1 https://gitlab.com/unigespc/palabos.git "$PALABOS_DIR"
  else
    echo "  -> Found existing repository at $PALABOS_DIR"
  fi

  PERM_DIR=""
  if [ -d "$PALABOS_DIR/examples/showCases/permeability" ]; then
    PERM_DIR="$PALABOS_DIR/examples/showCases/permeability"
  elif [ -d "$PALABOS_DIR/examples/tutorial/permeability" ]; then
    PERM_DIR="$PALABOS_DIR/examples/tutorial/permeability"
  fi

  if [ -z "$PERM_DIR" ]; then
    echo "  [ERROR] Could not locate permeability example folder inside $PALABOS_DIR."
    exit 1
  fi

  echo "  -> Compiling Palabos permeability in $PERM_DIR using $(nproc) cores..."
  if [ -f "$PERM_DIR/Makefile" ]; then
    (cd "$PERM_DIR" && make -j"$(nproc)")
  elif [ -f "$PERM_DIR/CMakeLists.txt" ]; then
    mkdir -p "$PERM_DIR/build"
    (cd "$PERM_DIR/build" && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j"$(nproc)")
  else
    echo "  [ERROR] Neither Makefile nor CMakeLists.txt found in $PERM_DIR."
    exit 1
  fi

  if [ -x "$PERM_DIR/permeability" ]; then
    EXISTING_PALABOS="$PERM_DIR/permeability"
  elif [ -x "$PERM_DIR/build/permeability" ]; then
    EXISTING_PALABOS="$PERM_DIR/build/permeability"
  fi

  if [ -n "$EXISTING_PALABOS" ]; then
    echo "  -> Palabos compiled successfully: $EXISTING_PALABOS"
  else
    echo "  [ERROR] Build finished but 'permeability' executable was not found in $PERM_DIR."
    exit 1
  fi
fi

echo ""
echo "=================================================================="
echo "  [SUCCESS] Geotom DRP Localhost Studio is ready to launch!"
echo "  - Fortran templates : $SCRIPT_DIR/solvers/"
echo "  - Palabos binary    : $EXISTING_PALABOS"
echo ""
echo "  Start the studio with:"
echo "    ./start_studio.sh"
echo "    # or: source .venv/bin/activate && streamlit run app.py"
echo "=================================================================="

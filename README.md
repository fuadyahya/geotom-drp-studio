# Geotom DRP Localhost Studio — v3.0

**Geotom DRP Localhost Studio** is an **ElevenLabs-inspired, Project-First Digital Rock Physics (DRP)** web workbench for WSL2 (Ubuntu). It runs the complete 5-step DRP pipeline—3D micro-CT slicing (**`.raw`** or **BMP/TIFF/PNG sequences**), Octave `m3phase` 2/3-phase encoding, rock material characterization (porosity, PSD & GSD), automated NIST Fortran (`amodel.f`, Garboczi `elas3d_mpi.f`) & Palabos 3D LBM simulations, Pore Network Modeling (PNM), and ParaView `.vti` / `.vtk` exports—without bundling large `.raw` rock datasets in Git.

> **Reference Handbook:** See [**`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf) for walkthroughs and ParaView rendering tips.

---

## Quick Start (WSL2 Ubuntu — 1-Line Copy-Paste)

On a fresh WSL2 Ubuntu terminal, copy and paste this single command to install all system compilers (`gfortran`, `OpenMPI`, `g++`, `cmake`, `make`), build `Palabos` inside `solvers/`, set up `.venv`, and launch the studio automatically:

```bash
git clone https://github.com/fuadyahya/geotom-drp-studio.git geotom_studio && cd geotom_studio && bash setup.sh
```

Once **`http://localhost:8501`** opens in your browser:
1. Click **`＋ New Project`** on the Home screen (or switch projects/settings in the left sidebar) and point to your own local rock `.raw` file or `BMP/TIFF/PNG` slice folder (via **`📁 Browse Folder`** or WSL2/Windows path input).
2. All solver paths (`solvers/amodel.f`, `solvers/elas3d_mpi.f`, and the compiled `Palabos` binary) are pre-configured automatically from the local `solvers/` directory and can be customized anytime under **⚙️ Solver Settings** in the left sidebar.

*(For subsequent runs after the initial setup, simply launch `./start_studio.sh` or `./.venv/bin/streamlit run app.py`.)*

---

## Highlights in v3.0

### 1. ElevenLabs-Inspired Studio UI + Instant Light / Dark Mode Toggle
- **Light Mode Default**: Crisp `#FFFFFF` canvas, `#FAFAFA` left navigation sidebar with `#ECECEE` hairline borders, jet-black `#0F0F10` rounded primary buttons, and geometric sans-serif typography (`Inter` / `Plus Jakarta Sans`).
- **One-Click Light / Dark Mode Toggle**: Top-right header switch dynamically updates CSS variables, Matplotlib figures, and the full-screen circular loading modal between clean Light Mode and high-contrast Dark + Amber Mode.
- **Theme-Aware Circular Loading Modal & `@st.dialog` Completion Alarm**: Full-screen circular spinner overlay during heavy WSL2 runs followed by a centered `@st.dialog` modal with a continuous Web Audio API `"beep-beep"` alert (every 1.5 s) until dismissed via **`✅ OK — Stop Alarm`**.

### 2. Project-First, Plug-and-Play Auto-Directory Workflow
- **Home (`"What rock sample would you like to analyze?"`)**: Create new projects in seconds or resume **Pinned / Recent Projects** with live `Step 1/5` → `5/5 Completed` progress tracking.
- **Modern Windows File Explorer Picker from WSL2**: Click **`📁 Browse Folder`** (or **`📁 Browse File`** in Solver Settings) to open a native TopMost Windows File Explorer dialog (`powershell.exe -NoProfile -STA`) with automatic `D:\...` / `\\wsl.localhost\...` → `/mnt/d/...` `wslpath -u` conversion.
- **100% Portable Bundled Solvers & Auto-Detect**: Ships `solvers/amodel.f` and `solvers/elas3d_mpi.f` inside the repository using relative `BASE_DIR` paths, auto-detects compiled Palabos binaries across `solvers/palabos`, `$HOME/palabos`, `/mnt/*/palabos`, and `PATH`, and includes a 1-click **`⚡ Auto-Install & Compile Palabos (WSL2)`** button in **⚙️ Solver Settings**.
- **Automatic Project Directory Tree**:
  ```text
  projects/<project_slug>/
  ├── 01_subvolumes/
  ├── 02_material/
  ├── 03_physics/
  │   ├── resistivity/
  │   ├── elasticity/
  │   └── permeability/
  ├── 04_pnm/
  ├── 05_paraview/
  └── project.json
  ```

### 3. Strict 5-Step Gated Horizontal Pill Stepper
A custom pill stepper (`1. Import & Slicing` → `2. Material` → `3. Physics Sim` → `4. Pore Network` → `5. Summary & ParaView`) verifies completion against both `project.json` and physical output files:
- **Step 2 (`Material`)** unlocks after Step 1 exports `*_pore_mask.npy` and Fortran `Data_*.txt` (`m3phase` 2-phase or 3-phase).
- **Step 3 (`Physics Sim`)** unlocks after Step 2 saves porosity, 3-axis percolation, PSD, and GSD outputs.
- **Step 4 (`Pore Network`)** unlocks **only after all three Step 3 solvers complete** (*Resistivity `amodel.f` ✓*, *Garboczi Elasticity `elas3d_mpi.f` ✓*, **and** *Palabos 3D Permeability ✓*).
- **Step 5 (`Summary & ParaView`)** unlocks after Step 4 extracts the 3D PNM and writes `05_paraview/*_pnm_network.vtk`.

### 4. Dual Synchronized Coordinate & Dimension Controls (`Slider + Number Input`)
- Every slicing dimension (`nx, ny, nz` or locked cube `N`, safe down to `min_val = 1` for thin stacks) and starting coordinate (`X0, Y0, Z0`) pairs a **Slider** and a **Number Input** synchronized two-ways via `st.session_state` callbacks, accompanied by 4 live **Volume Telemetry Cards** and reusable **Pore Modeling Variation** generators across Steps 1–4.

---

## Repository Structure

```text
geotom_studio/
├── .streamlit/
│   └── config.toml      # Default Light Mode Studio theme configuration
├── solvers/
│   ├── amodel.f         # Bundled NIST 3D electrical resistivity FEM template
│   └── elas3d_mpi.f     # Bundled Garboczi 3D MPI linear elasticity FEM template
├── setup.sh             # One-command WSL2 apt + Palabos + .venv setup & Streamlit launcher
├── setup_wsl.sh         # Standalone WSL2 environment & Palabos setup script
├── start_studio.sh      # Fast launcher for subsequent runs using existing .venv
├── app.py               # v3.0 Project-First UI, Light/Dark toggle, 5-step gated stepper & synced controls
├── drp_engine.py        # Project auto-directory manager, Windows pickers, universal DRP & solver engine
├── requirements.txt     # Python dependencies (streamlit, numpy, scipy, matplotlib, pandas, pillow, scikit-image)
├── docs/
│   └── Geotom_DRP_Localhost_Studio_User_Guide.pdf
└── README.md
```

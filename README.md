# Geotom DRP Localhost Studio — v3.0

**Geotom DRP Localhost Studio v3.0** is an **ElevenLabs-inspired, Project-First Digital Rock Physics (DRP)** web workbench built on Streamlit for WSL2. It unifies 3D micro-CT slicing (from either **2D BMP/TIFF/PNG slice sequences** or **3D `.raw` volumes**), Octave `m3phase` 2/3-phase encoding, rock material characterization, automated NIST Fortran (`amodel.f`, Garboczi `elas3d_mpi.f`) & Palabos 3D LBM simulations, Pore Network Modeling (PNM), and ParaView `.vti` / `.vtk` exports into a zero-manual-setup 5-step workflow.

> **Reference Handbook:** See [**`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf) for WSL2 solver prerequisites and ParaView rendering tips.

---

## Highlights in v3.0

### 1. ElevenLabs-Inspired Studio UI + Instant Light / Dark Mode Toggle
- **Light Mode Default**: Crisp `#FFFFFF` canvas, `#FAFAFA` left navigation sidebar with `#ECECEE` hairline borders, jet-black `#0F0F10` rounded primary buttons, and geometric sans-serif typography (`Inter` / `Plus Jakarta Sans`).
- **One-Click Light / Dark Mode Toggle**: Top-right header switch dynamically updates CSS variables, Matplotlib figures, and the full-screen circular loading modal between clean Light Mode and high-contrast Dark + Amber Mode.
- **Theme-Aware Circular Loading Modal & Continuous "Beep-Beep" Completion Alarm**: Full-screen circular spinner overlay during heavy WSL2 runs followed by a continuous Web Audio API `"beep-beep"` alert (every 1.5 s) until dismissed via **"OK — Stop Alarm"**.

### 2. Project-First, Zero-Manual-Setup Auto-Directory Workflow
- **Home (`"What rock sample would you like to analyze?"`)**: Create new projects in seconds or resume **Pinned / Recent Projects** with live `Step 1/5` → `5/5 Completed` progress tracking.
- **Native Windows Folder Picker from WSL2**: Click **`📁 Pilih Folder Data`** to open a native Windows `FolderBrowserDialog` (`powershell.exe` + automatic `D:\...` → `/mnt/d/...` `wslpath` conversion), with text path input and detected-subfolder dropdown fallbacks.
- **Automatic Dataset Scanner & Auto-Directory Provisioning**: Automatically detects `.raw` volumes vs. `BMP/TIFF/PNG` slice stacks (`Nx × Ny × Nz` header scan with zero full-stack RAM load) and provisions the entire project workspace automatically:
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
A custom pill stepper (`1. Import & Slicing` → `2. Material` → `3. Physics Sim` → `4. Pore Network` → `5. Summary & ParaView`) enforces reproducible scientific progression verified against both `project.json` and physical output files:
- **Step 2 (`Material`)** unlocks after Step 1 exports `*_pore_mask.npy` and Fortran `Data_*.txt` (`m3phase` 2-phase or 3-phase).
- **Step 3 (`Physics Sim`)** unlocks after Step 2 saves porosity, 3-axis percolation, PSD, and GSD outputs.
- **Step 4 (`Pore Network`)** unlocks **only after all three Step 3 solvers complete** (*Resistivity `amodel.f` ✓*, *Garboczi Elasticity `elas3d_mpi.f` ✓*, **and** *Palabos 3D Permeability ✓*), tracked by a live 3-solver checklist.
- **Step 5 (`Summary & ParaView`)** unlocks after Step 4 extracts the 3D PNM and writes `05_paraview/*_pnm_network.vtk`.

### 4. Dual Synchronized Coordinate & Dimension Controls (`Slider + Number Input`)
- Every slicing dimension (`nx, ny, nz` or locked cube `N`) and starting coordinate (`X0, Y0, Z0`) pairs a **Slider** and a **Number Input** synchronized two-ways via `st.session_state` callbacks—drag for quick visual exploration or type exact voxel indices (e.g. `600`) with automatic safe bounds clamping.
- Accompanied by 4 live **Volume Telemetry Cards** (original stack `Nx × Ny × Nz` & `mm`, sub-sample box & `%`, physical sub-volume `µm`, and RAM footprint `MB`) plus reusable **Pore Modeling Variation** generators across Steps 1–4.

---

## Quick Start (WSL2 Ubuntu)

### Prerequisites
- **WSL2 Ubuntu** with Python 3.10+
- **Fortran & OpenMPI** (for Step 3 solvers):
  ```bash
  sudo apt update && sudo apt install gfortran openmpi-bin libopenmpi-dev
  ```
- **Palabos** compiled `permeability` binary (for Step 3 LBM permeability)

### Launch Studio
```bash
git clone https://github.com/fuadyahya/geotom-drp-studio.git
cd geotom-drp-studio
chmod +x start_studio.sh
./start_studio.sh
```

Open **`http://localhost:8501`** in your browser. Configure local solver paths once under **⚙️ Solver Settings** in the left sidebar.

---

## Repository Structure

```text
geotom-drp-studio/
├── .streamlit/
│   └── config.toml      # Default Light Mode Studio theme configuration
├── app.py               # v3.0 Project-First UI, Light/Dark toggle, 5-step gated stepper & synced controls
├── drp_engine.py        # Project auto-directory manager, Windows folder picker, universal DRP & Fortran/Palabos engine
├── requirements.txt     # Python dependencies (streamlit, numpy, scipy, matplotlib, pandas, pillow, scikit-image)
├── start_studio.sh      # Virtualenv bootstrap & Streamlit server launcher
├── docs/
│   └── Geotom_DRP_Localhost_Studio_User_Guide.pdf
└── README.md
```

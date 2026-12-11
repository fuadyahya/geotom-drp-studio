# Geotom DRP Localhost Studio

**Geotom DRP Localhost Studio** is a local Streamlit web application designed for WSL2 to run an end-to-end **Digital Rock Physics (DRP)** workflow—from 3D micro-CT sub-volume extraction and material characterization to automated Fortran/Palabos physics simulations, Pore Network Modeling (PNM), and ParaView 3D visualization exports.

> **Full Step-by-Step Documentation:** See the illustrated [**User Guide (`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`)**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf) for detailed WSL2 path configuration, annotated UI screenshots, and solver setup instructions.

---

## Core Workflow (5 Interactive Tabs)

1. **Tab 1 — Sub-Volume Cropping & Otsu Validation (`Crop / Otsu`)**
   - Memory-mapped (`memmap`) reading of large 8-bit 3D micro-CT `.raw` volumes (e.g., $1000^3$ voxels) with low RAM overhead.
   - Extract custom or preset cubic sub-volumes (e.g., $100^3$ voxels), validate binary masks against independent Otsu thresholding, and export solver-ready inputs (`.npy`, Fortran `.txt`, Palabos `.dat`, and ParaView `.vti`).
2. **Tab 2 — Rock Material Analysis (`Material Analysis`)**
   - Compute total, effective, and isolated porosity along with 3-axis percolation checks.
   - Perform 3D connected-component labeling and watershed segmentation to generate Pore Size Distribution (PSD) and Grain Size Distribution (GSD) metrics and histograms ($\mu\text{m}$).
3. **Tab 3 — Physics Simulation & Automated Code Patching (`Auto-Edit Fortran / Palabos`)**
   - Configure physical inputs in the browser to safely copy and auto-edit verified source lines in **`amodel.f`** (electrical resistivity / Archie's formation factor) and **`elas3d_mpi.f`** (elastic moduli $K, G, E, \nu$ and velocities $V_p, V_s$), with a transparent line-diff audit log.
   - Automatically compile and execute solvers via `gfortran`, `mpif90`/`mpirun` (OpenMPI), and **Palabos 3D** Lattice Boltzmann permeability ($k$ in mD).
4. **Tab 4 — Pore Network Modeling (`PNM`)**
   - Extract 3D pore bodies and throats, calculate Mean Coordination Number ($Z$) and tortuosity estimates, plot topology distributions, and export `*_pnm_network.vtk` for ParaView **Glyph & Tube** rendering.
5. **Tab 5 — Multi-Sample Summary & ParaView Converter (`Rekap & ParaView .vti Converter`)**
   - Aggregate metrics across multiple processed sub-samples (`Sub_01`, `Sub_02`, `Sub_03`, ...) into a consolidated comparison table with one-click CSV export.
   - Standalone converter to transform any 3D `.npy` or `.txt` rock matrix directly into ParaView `.vti` format.

---

## Quick Start (WSL2 Ubuntu)

### Prerequisites
- **WSL2 Ubuntu** with Python 3.10+
- **Fortran & MPI** (for Tab 3 physics solvers): `sudo apt update && sudo apt install gfortran openmpi-bin libopenmpi-dev`
- **Palabos** compiled permeability binary (optional, required only for LBM permeability runs)

### Launch Studio
```bash
git clone https://github.com/fuadyahya/geotom-drp-studio.git
cd geotom-drp-studio
chmod +x start_studio.sh
./start_studio.sh
```

Or run manually inside your Python environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py --server.port 8501
```

Then open **`http://localhost:8501`** in your browser and follow [**`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf).

---

## Repository Structure

```text
geotom-drp-studio/
├── app.py               # Streamlit 5-tab Digital Rock Physics UI
├── drp_engine.py        # Core DRP processing, auto-edit Fortran/Palabos runner, PNM & VTK/VTI exporters
├── requirements.txt     # Python dependencies (streamlit, numpy, scipy, matplotlib, pandas)
├── start_studio.sh      # One-command virtualenv setup & Streamlit launcher
├── docs/
│   └── Geotom_DRP_Localhost_Studio_User_Guide.pdf
└── README.md
```

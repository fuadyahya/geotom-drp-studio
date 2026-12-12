# Geotom DRP Localhost Studio — v2.0 (Universal Edition)

**Geotom DRP Localhost Studio v2.0** is an interactive Streamlit workbench built for WSL2 to run an end-to-end **Digital Rock Physics (DRP)** pipeline on **any 3D digital rock dataset**—supporting both **2D BMP/TIFF/PNG CT slice sequences** and **3D `.raw` micro-CT volumes**, Octave `m3phase` 2-phase & 3-phase microstructure encoding, diagenetic/fracture pore structure variations, automated NIST Fortran (`amodel.f`, Garboczi `elas3d_mpi.f`) & Palabos 3D LBM simulations, Pore Network Modeling (PNM), and ParaView `.vti` / `.vtk` exports.

> **Illustrated Step-by-Step Handbook:** Refer to [**`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf) for WSL2 path configuration, solver setup, and ParaView rendering workflows.

---

## What's New in v2.0 (Universal Edition)

- **Universal 3D Rock Input (`BMP / TIFF Image Sequence` & `.raw` Volumes)**:
  - Auto-scans WSL2 folders containing 2D micro-CT slices (`.bmp`, `.tif`, `.tiff`, `.png` with natural alphanumeric sorting, plus multi-page 3D TIFF stacks) or 3D `.raw` files (`uint8`, `uint16`, `float32`).
  - Zero-RAM stack header detection (`Nx × Ny × Nz`) from the first image header and slice count.
- **Flexible Cube & Non-Cube Lazy Slicing (`nx, ny, nz` & `x0, y0, z0`)**:
  - Toggle **Lock Cube (`nx = ny = nz`)** or specify arbitrary rectangular domains (`nx`, `ny`, `nz` independently).
  - Lazy slice reader loads **only** active slices `z0 .. z0 + nz - 1` and crops `[x0:x0+nx, y0:y0+ny]` on the fly.
- **Original vs. Sub-Sample Volume Telemetry**:
  - Real-time telemetry cards comparing original stack geometry (`Nx × Ny × Nz`, physical `mm`) against sub-sample dimensions, voxel fraction (`%`), physical sub-box (`µm`), active slice filenames/ranges, and RAM estimates (`MB`).
- **Octave `m3phase` & NIST Fortran Multi-Phase Converter**:
  - Supports **2-Phase** (`1=Matrix, 2=Pore` or `1=Pore, 2=Matrix`) and **3-Phase** (`1=Matrix, 2=Rim/Cement, 3=Pore` via morphological grain-rim dilation, 3-class Multi-Otsu grayscale segmentation, or Octave `ms3phase.m` discrete BMP intensity mapping).
  - Exports **1-Column Fortran F-order** (`i` fastest → `j` → `k`) and **4-Column (`i j k phase`)** tables with live phase-fraction previews.
- **Full Garboczi Elasticity (`elas3d_mpi.f`) Support**:
  - Dynamically patches non-cubic `(nx, ny, nz)` dimensions, `nphase` (`2` or `3`), and `phasemod_init` bulk/shear moduli (`K`, `G`) safely without out-of-bounds phase writes.
  - Built-in rock physics presets: *Pure Quartz Sandstone (K=37, G=44 GPa)*, *NIST Default (K=37, G=76.8 GPa)*, *Calcite / Carbonate (K=76.8, G=32 GPa)*, *3-Phase Sandstone + Clay Rim*, and *Dry Rock Frame*.
- **Reusable Pore Modeling Variation Generator**:
  - Available directly inside Material, Resistivity, Elasticity, Permeability, and PNM tabs to synthesize *Dissolution (Dilation)*, *Cementation (Erosion)*, *Morphological Opening/Closing*, and *Synthetic Planar Micro-Fractures (XY / XZ / YZ planes)* as new sub-samples for side-by-side comparison.
- **Modern Dark + Amber UI, Circular Loading Overlay & Continuous "Beep-Beep" Completion Alarm**:
  - Clean dark slate theme with `#facc15` amber accents, full-screen circular loading modal during heavy WSL2 computations, and a continuous Web Audio API `"beep-beep"` completion alarm (every 1.5 s) that repeats until dismissed via **"OK — Stop Alarm"**.

---

## 5-Tab Workflow Overview

1. **Tab 1 — Universal Slicing, Otsu & `m3phase`**: Lazy BMP/TIFF & `.raw` cropping, volume telemetry, 3D Otsu/manual segmentation validation, and 2/3-phase `m3phase` Fortran/ParaView export.
2. **Tab 2 — Material Analysis**: Total, effective (3-axis percolating), and isolated porosity, plus 3D watershed Pore Size Distribution (PSD) and Grain Size Distribution (GSD) histograms (`µm`).
3. **Tab 3 — Physics Solvers (`amodel.f`, Garboczi `elas3d_mpi.f`, Palabos 3D)**: Transparent source auto-patching, line-diff auditing, `gfortran` / `mpifort` compilation, and execution for electrical conductivity/Archie ($F, m$), elastic moduli & wave velocities ($K, G, E, \nu, V_p, V_s$), and LBM permeability ($k$ in mD).
4. **Tab 4 — Pore Network Model (PNM)**: 3D pore-body and throat extraction, Mean Coordination Number ($Z$), geometric tortuosity, and ParaView PolyData `*_pnm_network.vtk` export.
5. **Tab 5 — Multi-Sample Rekap & ParaView `.vti` Converter**: Side-by-side comparison table across all sub-samples and pore variations (CSV export) + standalone cubic/non-cubic `.npy` / 1-col / 4-col `.txt` → `.vti` converter.

---

## Quick Start (WSL2 Ubuntu)

### Prerequisites
- **WSL2 Ubuntu** with Python 3.10+
- **Fortran & OpenMPI** (for Tab 3 solvers):
  ```bash
  sudo apt update && sudo apt install gfortran openmpi-bin libopenmpi-dev
  ```
- **Palabos** compiled `permeability` binary (required only for Tab 3 LBM permeability runs)

### Launch Studio
```bash
git clone https://github.com/fuadyahya/geotom-drp-studio.git
cd geotom-drp-studio
chmod +x start_studio.sh
./start_studio.sh
```

Open **`http://localhost:8501`** in your browser. For a visual walkthrough, see [**`docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf`**](docs/Geotom_DRP_Localhost_Studio_User_Guide.pdf).

---

## Repository Structure

```text
geotom-drp-studio/
├── .streamlit/
│   └── config.toml      # Dark slate + amber (#facc15) theme configuration
├── app.py               # Streamlit v2.0 5-tab Digital Rock Physics workbench
├── drp_engine.py        # Universal BMP/TIFF/.raw I/O, m3phase, pore variations, Fortran/Palabos runners & VTK/VTI exporters
├── requirements.txt     # Python dependencies (streamlit, numpy, scipy, matplotlib, pandas, pillow, scikit-image)
├── start_studio.sh      # Virtualenv bootstrap & Streamlit server launcher
├── docs/
│   └── Geotom_DRP_Localhost_Studio_User_Guide.pdf
└── README.md
```

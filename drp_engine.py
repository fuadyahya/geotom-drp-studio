"""
Core Digital Rock Physics (DRP) Engine for Geotom DRP Localhost Studio v3.0.
ElevenLabs-Inspired Project-First Architecture + Full Universal DRP Compute Engine.

Supports:
- Project-First Auto-Directory Manager (`01_subvolumes`, `02_material`, `03_physics/{resistivity,elasticity,permeability}`,
  `04_pnm`, `05_paraview`, `project.json`) & strict 5-step gate verification
- WSL2 -> Native Windows Folder Picker (`powershell.exe` WinForms FolderBrowserDialog) + `wslpath` converter & fallbacks
- Universal 3D Input:
  * BMP / TIFF / PNG 2D Image Sequence folders & multi-page 3D TIFF stacks (zero-RAM header scan + lazy Z/XY crop)
  * Memory-mapped 3D .raw volumes (cubic & non-cubic nx x ny x nz, uint8 / uint16 / float32)
- Volume vs Sub-Sample Telemetry (dimensions, physical mm/um sizes, slice bounds, RAM estimates)
- Otsu & Multi-Otsu thresholding + Octave `m3phase` compatible 2-phase & 3-phase numeric converters
  (1-column Fortran F-order & 4-column `i j k phase` exports)
- Material analysis: total/effective/isolated porosity, 3-axis percolation, 3D watershed PSD & GSD (um)
- Pore Modeling Variations: Dissolution (Dilation), Cementation (Erosion), Morphological Opening/Closing,
  and Synthetic Planar Micro-Fractures (X/Y/Z)
- Auto-patching & running NIST `amodel.f` (2/3-phase Resistivity), Garboczi `elas3d_mpi.f` (2/3-phase MPI Elasticity
  with non-cubic nx, ny, nz & mineral presets), and Palabos 3D LBM Permeability
- Pore Network Model (PNM) extraction & native ParaView exporters (.vti XML ImageData & .vtk PolyData)
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from skimage.filters import threshold_multiotsu as _sk_multiotsu
except Exception:  # pragma: no cover - fallback provided below
    _sk_multiotsu = None


IMAGE_EXTENSIONS = {".bmp", ".tif", ".tiff", ".png"}

PROJECT_SUBDIRS = (
    "01_subvolumes",
    "02_material",
    "03_physics/resistivity",
    "03_physics/elasticity",
    "03_physics/permeability",
    "04_pnm",
    "05_paraview",
)

GARBOCZI_PRESETS: dict[str, dict[str, Any]] = {
    "Pure Quartz Sandstone (K=37, G=44 GPa)": {
        "nphase": 2,
        "phases": [
            {"name": "Quartz Matrix", "K_GPa": 37.0, "G_GPa": 44.0, "rho_kgm3": 2650.0},
            {"name": "Brine Pore Fluid", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
        ],
        "description": "Mavko/Garboczi clean quartz sandstone saturated with brine.",
    },
    "NIST Default (K=37, G=76.8 GPa)": {
        "nphase": 2,
        "phases": [
            {"name": "NIST Solid Phase", "K_GPa": 37.0, "G_GPa": 76.8, "rho_kgm3": 2650.0},
            {"name": "Pore Fluid", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
        ],
        "description": "NISTIR 6269 reference solid-fluid elastic moduli.",
    },
    "Calcite / Carbonate (K=76.8, G=32 GPa)": {
        "nphase": 2,
        "phases": [
            {"name": "Calcite Matrix", "K_GPa": 76.8, "G_GPa": 32.0, "rho_kgm3": 2710.0},
            {"name": "Brine Pore Fluid", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
        ],
        "description": "Limestone / carbonate matrix (calcite K=76.8 GPa, G=32.0 GPa) saturated with brine.",
    },
    "3-Phase Sandstone + Clay Rim": {
        "nphase": 3,
        "phases": [
            {"name": "Quartz Matrix (Phase 1)", "K_GPa": 37.0, "G_GPa": 44.0, "rho_kgm3": 2650.0},
            {"name": "Clay / Cement Rim (Phase 2)", "K_GPa": 21.0, "G_GPa": 7.0, "rho_kgm3": 2580.0},
            {"name": "Brine Pore Fluid (Phase 3)", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
        ],
        "description": "3-phase Garboczi model: quartz grains coated by pore-lining clay/cement rim + brine.",
    },
    "Dry Rock Frame (K_pore=0, G_pore=0 GPa)": {
        "nphase": 2,
        "phases": [
            {"name": "Mineral Matrix", "K_GPa": 37.0, "G_GPa": 44.0, "rho_kgm3": 2650.0},
            {"name": "Dry Vacuum / Air Pore", "K_GPa": 0.0, "G_GPa": 0.0, "rho_kgm3": 1.2},
        ],
        "description": "Drained / dry rock frame moduli (K_dry, G_dry) without pore fluid stiffening.",
    },
}


# ---------------------------------------------------------------------------
# 0. WSL2 <-> Windows Path Conversion, Native Folder Picker & Project Manager
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def windows_to_wsl_path(raw_path: str) -> str:
    """
    Converts a Windows path (e.g. `D:\\Geotom\\UAS_Kirby` or `\\\\wsl.localhost\\Ubuntu\\home\\...`)
    to a clean WSL2 POSIX path (`/mnt/d/Geotom/UAS_Kirby`), while leaving POSIX paths intact.
    """
    s = (raw_path or "").strip().strip('"').strip("'")
    if not s:
        return ""
    if s.startswith("/"):
        return s

    # Try native `wslpath -u` first when running inside WSL2
    if shutil.which("wslpath"):
        try:
            proc = subprocess.run(
                ["wslpath", "-u", s],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass

    # Pure-Python fallback for drive letters `C:\...` or `D:/...`
    m_drive = re.match(r"^([A-Za-z]):[\\/](.*)$", s)
    if m_drive:
        drive = m_drive.group(1).lower()
        rest = m_drive.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}".rstrip("/")

    # Pure-Python fallback for UNC WSL paths `\\wsl.localhost\Distro\...` or `\\wsl$\Distro\...`
    m_wsl = re.match(r"^\\\\(?:wsl\.localhost|wsl\$)\\[^\\]+\\(.*)$", s, flags=re.IGNORECASE)
    if m_wsl:
        rest = m_wsl.group(1).replace("\\", "/")
        return f"/{rest}".rstrip("/")

    return s.replace("\\", "/")


def wsl_to_windows_path(wsl_path: str) -> str:
    """Converts a WSL2 `/mnt/<drive>/...` path to `D:\\...` for seeding Windows dialogs."""
    s = (wsl_path or "").strip()
    m = re.match(r"^/mnt/([a-zA-Z])(?:/(.*))?$", s)
    if m:
        drv = m.group(1).upper()
        rest = (m.group(2) or "").replace("/", "\\")
        return f"{drv}:\\{rest}"
    if shutil.which("wslpath") and s.startswith("/"):
        try:
            proc = subprocess.run(
                ["wslpath", "-w", s],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except Exception:
            pass
    return ""


def find_powershell_exe() -> str | None:
    """Finds `powershell.exe` in PATH or standard Windows mount locations inside WSL2."""
    found = shutil.which("powershell.exe")
    if found:
        return found
    candidates = [
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
        "/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def pick_folder_windows_dialog(initial_dir: str = "", timeout_sec: int = 120) -> tuple[str | None, str | None]:
    """
    Opens the modern Windows File Explorer folder picker from WSL2 via
    `powershell.exe -NoProfile -STA` using `System.Windows.Forms.OpenFileDialog`
    (`ValidateNames=$false`, `CheckFileExists=$false`, `CheckPathExists=$true`,
    `FileName='Pilih Folder Ini'`) attached to a TopMost hidden owner form so it
    always surfaces in front of the browser.

    Converts the selected Windows path (`D:\\...` or `\\\\wsl.localhost\\...`)
    to a WSL2 path via `wslpath -u` (with pure-Python fallback) and returns
    `(selected_wsl_path, error_message)`.
    """
    ps_exe = find_powershell_exe()
    if not ps_exe:
        return None, "powershell.exe tidak ditemukan di environment ini. Gunakan input teks atau dropdown folder."

    win_seed = wsl_to_windows_path(initial_dir) if initial_dir else ""
    seed_escaped = win_seed.replace("'", "''")
    init_dir_clause = (
        f"if (Test-Path -LiteralPath '{seed_escaped}') {{ $dlg.InitialDirectory = '{seed_escaped}' }}; "
        if seed_escaped
        else ""
    )

    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "[System.Windows.Forms.Application]::EnableVisualStyles(); "
        "$owner = New-Object System.Windows.Forms.Form; "
        "$owner.TopMost = $true; "
        "$owner.StartPosition = 'CenterScreen'; "
        "$owner.ShowInTaskbar = $false; "
        "$owner.Width = 1; "
        "$owner.Height = 1; "
        "$owner.Opacity = 0; "
        "$owner.Show(); "
        "$owner.Activate(); "
        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
        "$dlg.Title = 'Geotom DRP Studio v3.0 — Pilih Folder Data Batuan (.raw / BMP / TIFF)'; "
        "$dlg.ValidateNames = $false; "
        "$dlg.CheckFileExists = $false; "
        "$dlg.CheckPathExists = $true; "
        "$dlg.FileName = 'Pilih Folder Ini'; "
        "$dlg.Filter = 'All Files (*.*)|*.*'; "
        + init_dir_clause
        + "$res = $dlg.ShowDialog($owner); "
        "$owner.Close(); "
        "$owner.Dispose(); "
        "if ($res -eq [System.Windows.Forms.DialogResult]::OK) { "
        "  $sel = $dlg.FileName; "
        "  if (Test-Path -LiteralPath $sel -PathType Container) { $folder = $sel } "
        "  else { $folder = [System.IO.Path]::GetDirectoryName($sel) }; "
        "  if ($folder) { Write-Output $folder } "
        "}"
    )

    try:
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-STA", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=int(timeout_sec),
        )
    except subprocess.TimeoutExpired:
        return None, f"Dialog pemilihan folder melewati batas waktu ({timeout_sec} detik)."
    except Exception as exc:
        return None, f"Gagal membuka Windows File Explorer: {exc}"

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None, None  # User clicked Cancel
    win_selected = lines[-1]
    return windows_to_wsl_path(win_selected), None


def pick_file_windows_dialog(
    title: str = "Geotom DRP Studio — Pilih File Solver",
    initial_dir: str = "",
    file_filter: str = "All Files (*.*)|*.*",
    timeout_sec: int = 120,
) -> tuple[str | None, str | None]:
    """
    Opens the modern Windows File Explorer file picker from WSL2 via
    `powershell.exe -NoProfile -STA` with a TopMost CenterScreen hidden owner form
    and automatically converts the selected path to WSL2 via `wslpath -u`.
    """
    ps_exe = find_powershell_exe()
    if not ps_exe:
        return None, "powershell.exe tidak ditemukan di environment ini. Silakan ketik path WSL2 secara manual."

    title_esc = title.replace("'", "''")
    filter_esc = file_filter.replace("'", "''")
    seed_dir = initial_dir
    if seed_dir and Path(seed_dir).is_file():
        seed_dir = str(Path(seed_dir).parent)
    win_seed = wsl_to_windows_path(seed_dir) if seed_dir else ""
    seed_esc = win_seed.replace("'", "''")
    init_dir_clause = (
        f"if (Test-Path -LiteralPath '{seed_esc}') {{ $dlg.InitialDirectory = '{seed_esc}' }}; "
        if seed_esc
        else ""
    )

    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms; "
        "[System.Windows.Forms.Application]::EnableVisualStyles(); "
        "$owner = New-Object System.Windows.Forms.Form; "
        "$owner.TopMost = $true; "
        "$owner.StartPosition = 'CenterScreen'; "
        "$owner.ShowInTaskbar = $false; "
        "$owner.Width = 1; "
        "$owner.Height = 1; "
        "$owner.Opacity = 0; "
        "$owner.Show(); "
        "$owner.Activate(); "
        "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
        f"$dlg.Title = '{title_esc}'; "
        "$dlg.ValidateNames = $true; "
        "$dlg.CheckFileExists = $true; "
        "$dlg.CheckPathExists = $true; "
        f"$dlg.Filter = '{filter_esc}'; "
        + init_dir_clause
        + "$res = $dlg.ShowDialog($owner); "
        "$owner.Close(); "
        "$owner.Dispose(); "
        "if ($res -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dlg.FileName }"
    )

    try:
        proc = subprocess.run(
            [ps_exe, "-NoProfile", "-STA", "-Command", ps_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=int(timeout_sec),
        )
    except subprocess.TimeoutExpired:
        return None, f"Dialog pemilihan file melewati batas waktu ({timeout_sec} detik)."
    except Exception as exc:
        return None, f"Gagal membuka Windows File Explorer: {exc}"

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None, None  # User clicked Cancel
    return windows_to_wsl_path(lines[-1]), None


def auto_detect_palabos(base_dir: str | Path | None = None) -> str:
    """
    Portable multi-laptop auto-detector for a compiled Palabos `permeability` binary.
    Checks in fast priority order:
      1. `shutil.which("permeability")` in PATH
      2. `$HOME/palabos/examples/tutorial/permeability/permeability` & `$HOME/palabos*` recursive scan
      3. `<base_dir>/solvers/permeability` (if bundled/placed locally)
      4. `/mnt/*/palabos*` recursive scan (only descending into `palabos*` folders, never full C:\\ scan)
    """
    def _is_valid_binary(p: Path) -> bool:
        try:
            if not p.is_file():
                return False
            if p.suffix.lower() in {".cpp", ".cc", ".c", ".h", ".hh", ".hpp", ".o", ".txt", ".md", ".py", ".sh", ".makefile"}:
                return False
            if os.access(p, os.X_OK):
                return True
            with p.open("rb") as fh:
                magic = fh.read(4)
            return magic == b"\x7fELF"
        except Exception:
            return False

    # 1. PATH lookup
    in_path = shutil.which("permeability")
    if in_path and _is_valid_binary(Path(in_path)):
        return in_path

    # 2. Fast standard locations: prioritize repo-local solvers/ first, then $HOME/palabos
    home = Path.home()
    quick_candidates: list[Path] = []
    if base_dir is not None:
        bd = Path(base_dir)
        quick_candidates.extend([
            bd / "solvers" / "permeability",
            bd / "solvers" / "palabos" / "examples" / "showCases" / "permeability" / "permeability",
            bd / "solvers" / "palabos" / "examples" / "tutorial" / "permeability" / "permeability",
        ])
    quick_candidates.extend([
        home / "palabos" / "examples" / "showCases" / "permeability" / "permeability",
        home / "palabos" / "examples" / "tutorial" / "permeability" / "permeability",
    ])

    for cand in quick_candidates:
        if _is_valid_binary(cand):
            return str(cand)

    # 3. Search inside $HOME/palabos* directories
    try:
        for p_root in sorted(home.glob("palabos*")):
            if p_root.is_dir():
                for hit in p_root.rglob("permeability"):
                    if _is_valid_binary(hit):
                        return str(hit)
    except Exception:
        pass

    # 4. Search inside /mnt/<drive>/palabos* directories (safe & fast across laptops)
    mnt_dir = Path("/mnt")
    if mnt_dir.is_dir():
        try:
            for drv in sorted(mnt_dir.iterdir()):
                if not drv.is_dir() or len(drv.name) != 1:
                    continue
                for p_root in sorted(drv.glob("palabos*")):
                    if p_root.is_dir():
                        for hit in p_root.rglob("permeability"):
                            if _is_valid_binary(hit):
                                return str(hit)
        except Exception:
            pass

    return ""


def install_and_compile_palabos(
    base_dir: str | Path | None = None,
    install_dir: str | Path | None = None,
) -> tuple[bool, str, str]:
    """
    1-click WSL2 Palabos auto-installer & compiler:
      1. Returns immediately if an executable Palabos `permeability` binary already exists.
      2. Clones `https://gitlab.com/unigespc/palabos.git` (shallow `--depth 1`) to `~/palabos` if absent.
      3. Compiles `permeability` with `make -j$(nproc)` (supporting both Makefile and CMakeLists.txt
         across `examples/showCases/permeability` and `examples/tutorial/permeability`).
    Returns `(success, binary_path, combined_log)`.
    """
    logs: list[str] = []

    existing = auto_detect_palabos(base_dir)
    if existing and Path(existing).is_file():
        logs.append(f"[INFO] Existing Palabos binary detected: {existing}")
        return True, existing, "\n".join(logs)

    pal_dir = Path(install_dir) if install_dir is not None else (Path.home() / "palabos")
    nproc = str(max(1, os.cpu_count() or 2))

    if not pal_dir.exists():
        if not shutil.which("git"):
            return False, "", "[ERROR] `git` is not installed. Run `bash setup_wsl.sh` first."
        logs.append(f"[1/2] Cloning Palabos to {pal_dir} ...")
        rc_clone, out_clone = run_cmd(
            ["git", "clone", "--depth", "1", "https://gitlab.com/unigespc/palabos.git", str(pal_dir)],
            pal_dir.parent,
        )
        logs.append(out_clone)
        if rc_clone != 0:
            return False, "", "\n".join(logs)
    else:
        logs.append(f"[1/2] Using existing Palabos source directory: {pal_dir}")

    perm_dir: Path | None = None
    for rel in ("examples/showCases/permeability", "examples/tutorial/permeability"):
        cand_dir = pal_dir / rel
        if cand_dir.is_dir():
            perm_dir = cand_dir
            break

    if perm_dir is None:
        logs.append(f"[ERROR] Permeability example directory not found inside {pal_dir}.")
        return False, "", "\n".join(logs)

    logs.append(f"[2/2] Compiling Palabos permeability in {perm_dir} (-j{nproc}) ...")
    if (perm_dir / "Makefile").is_file():
        rc_build, out_build = run_cmd(["make", f"-j{nproc}"], perm_dir)
        logs.append(out_build)
        if rc_build != 0:
            logs.append("[HINT] Ensure build-essential & openmpi are installed (`bash setup_wsl.sh`).")
            return False, "", "\n".join(logs)
    elif (perm_dir / "CMakeLists.txt").is_file():
        if not shutil.which("cmake"):
            logs.append("[ERROR] `cmake` is not installed. Run `bash setup_wsl.sh` first.")
            return False, "", "\n".join(logs)
        bdir = perm_dir / "build"
        bdir.mkdir(exist_ok=True)
        rc_cfg, out_cfg = run_cmd(["cmake", "-DCMAKE_BUILD_TYPE=Release", ".."], bdir)
        logs.append(out_cfg)
        if rc_cfg != 0:
            logs.append("[HINT] Ensure `cmake`, `libopenmpi-dev`, and `libtbb-dev` are installed (`bash setup_wsl.sh`).")
            return False, "", "\n".join(logs)
        rc_mk, out_mk = run_cmd(["make", f"-j{nproc}"], bdir)
        logs.append(out_mk)
        if rc_mk != 0:
            return False, "", "\n".join(logs)
    else:
        logs.append(f"[ERROR] Neither Makefile nor CMakeLists.txt found in {perm_dir}.")
        return False, "", "\n".join(logs)

    for bin_cand in (perm_dir / "permeability", perm_dir / "build" / "permeability"):
        if bin_cand.is_file():
            logs.append(f"[SUCCESS] Compiled Palabos binary ready at: {bin_cand}")
            return True, str(bin_cand), "\n".join(logs)

    detected = auto_detect_palabos(base_dir)
    if detected:
        logs.append(f"[SUCCESS] Compiled Palabos binary ready at: {detected}")
        return True, detected, "\n".join(logs)

    logs.append("[ERROR] Build exited with 0, but `permeability` binary was not found.")
    return False, "", "\n".join(logs)


def check_solver_environment(
    amodel_tpl: str | Path,
    elas_tpl: str | Path,
    palabos_bin: str | Path,
) -> dict[str, dict[str, Any]]:
    """Checks availability of gfortran, mpif90/mpifort, mpirun, amodel.f, elas3d_mpi.f, and Palabos."""
    gfortran_p = shutil.which("gfortran") or ""
    mpif90_p = shutil.which("mpif90") or shutil.which("mpifort") or ""
    mpirun_p = shutil.which("mpirun") or ""

    amodel_s = str(amodel_tpl or "").strip()
    elas_s = str(elas_tpl or "").strip()
    pal_s = str(palabos_bin or "").strip()

    return {
        "gfortran": {"ok": bool(gfortran_p), "path": gfortran_p, "label": "gfortran"},
        "mpif90": {"ok": bool(mpif90_p), "path": mpif90_p, "label": "mpif90"},
        "mpirun": {"ok": bool(mpirun_p), "path": mpirun_p, "label": "mpirun"},
        "amodel.f": {"ok": bool(amodel_s) and Path(amodel_s).is_file(), "path": amodel_s, "label": "amodel.f"},
        "elas3d_mpi.f": {"ok": bool(elas_s) and Path(elas_s).is_file(), "path": elas_s, "label": "elas3d_mpi.f"},
        "Palabos": {"ok": bool(pal_s) and Path(pal_s).is_file(), "path": pal_s, "label": "Palabos"},
    }


def list_candidate_data_folders(search_roots: list[str | Path] | None = None) -> list[str]:
    """Scans common user & mounted drive folders up to depth 2 for rock dataset directories."""
    if search_roots is None:
        roots: list[str] = [str(Path.home())]
        mnt_dir = Path("/mnt")
        if mnt_dir.is_dir():
            for drv in sorted(mnt_dir.iterdir()):
                if drv.is_dir() and len(drv.name) == 1:
                    for sub_name in ("Geotom", "DRP", "RockData", "Datasets"):
                        cand = drv / sub_name
                        if cand.is_dir():
                            roots.append(str(cand))
        search_roots = roots
    candidates: list[str] = []
    seen: set[str] = set()

    for root_in in search_roots:
        rp = Path(root_in)
        if not rp.exists() or not rp.is_dir():
            continue
        dirs_to_check = [rp]
        try:
            for child in sorted(rp.iterdir(), key=natural_sort_key):
                if child.is_dir() and not child.name.startswith(".") and child.name not in ("workspace", "projects", ".venv"):
                    dirs_to_check.append(child)
        except Exception:
            continue

        for d in dirs_to_check:
            ds = str(d)
            if ds in seen:
                continue
            try:
                has_rock = any(
                    f.is_file() and (f.suffix.lower() == ".raw" or f.suffix.lower() in IMAGE_EXTENSIONS)
                    for _, f in zip(range(40), d.iterdir())
                )
                if has_rock:
                    seen.add(ds)
                    candidates.append(ds)
            except Exception:
                continue
    return candidates


def auto_detect_rock_folder(folder_path: str | Path, prefix_filter: str = "") -> dict[str, Any]:
    """
    Universal folder auto-detector for the `+ New Project` wizard.
    Automatically detects whether `folder_path` contains 3D `.raw` volumes,
    2D BMP/TIFF/PNG slice sequences, or both, and extracts original `(Nx, Ny, Nz)` dimensions.
    """
    norm_str = windows_to_wsl_path(str(folder_path))
    if not norm_str:
        return {"valid": False, "error": "Path folder masih kosong."}
    folder = Path(norm_str)
    if not folder.exists() or not folder.is_dir():
        return {"valid": False, "error": f"Folder tidak ditemukan: {folder}"}

    raw_scan = scan_raw_folder(folder)
    seq_scan = scan_image_sequence_folder(folder, prefix_filter=prefix_filter)

    has_raw = bool(raw_scan.get("valid"))
    has_seq = bool(seq_scan.get("valid"))

    if not has_raw and not has_seq:
        return {
            "valid": False,
            "folder": str(folder),
            "error": "Tidak ditemukan file volume `.raw` maupun rangkaian gambar (`.bmp`/`.tif`/`.tiff`/`.png`) di folder ini.",
        }

    detected_kind = "both" if (has_raw and has_seq) else ("raw" if has_raw else "image_sequence")
    return {
        "valid": True,
        "folder": str(folder),
        "detected_kind": detected_kind,
        "has_raw": has_raw,
        "has_seq": has_seq,
        "raw_scan": raw_scan,
        "seq_scan": seq_scan,
    }


def slugify_project_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return slug or f"project_{int(datetime.now().timestamp())}"


def ensure_project_directories(project_dir: str | Path) -> dict[str, Path]:
    """Creates the complete v3.0 project workspace folder hierarchy automatically."""
    pdir = Path(project_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"root": pdir}
    for rel in PROJECT_SUBDIRS:
        sub_p = pdir / rel
        sub_p.mkdir(parents=True, exist_ok=True)
        paths[rel] = sub_p
    return paths


def create_project(
    projects_root: str | Path,
    project_name: str,
    data_folder: str | Path,
    input_type: str,
    orig_dims: tuple[int, int, int],
    voxel_um: float = 2.25,
    pore_is_zero: bool = True,
    primary_file: str = "",
    secondary_file: str = "",
    raw_dtype: str = "uint8",
    seq_prefix: str = "",
    seq_role: str = "Grayscale CT → Segmentasi Otsu / Threshold",
    raw_single_role: str = "Pre-Segmented Binary (.raw)",
) -> dict[str, Any]:
    """Initializes a new v3.0 DRP project directory tree and writes `project.json`."""
    root = Path(projects_root)
    root.mkdir(parents=True, exist_ok=True)

    base_slug = slugify_project_name(project_name)
    slug = base_slug
    counter = 2
    while (root / slug / "project.json").exists():
        slug = f"{base_slug}_{counter}"
        counter += 1

    pdir = root / slug
    ensure_project_directories(pdir)

    now = _utc_now_iso()
    meta: dict[str, Any] = {
        "schema_version": "3.0",
        "slug": slug,
        "project_name": project_name.strip() or slug,
        "project_dir": str(pdir),
        "created_at": now,
        "updated_at": now,
        "pinned": False,
        "data_folder": windows_to_wsl_path(str(data_folder)),
        "input_type": input_type,  # "image_sequence" or "raw"
        "orig_dims": [int(orig_dims[0]), int(orig_dims[1]), int(orig_dims[2])],
        "voxel_um": float(voxel_um),
        "pore_is_zero": bool(pore_is_zero),
        "primary_file": primary_file,
        "secondary_file": secondary_file,
        "raw_dtype": raw_dtype,
        "seq_prefix": seq_prefix,
        "seq_role": seq_role,
        "raw_single_role": raw_single_role,
        "active_sub": "Sub_01",
        "subsamples": {},
        "step5_visited": False,
    }
    save_project(pdir, meta)
    return meta


def load_project(project_dir: str | Path) -> dict[str, Any]:
    pdir = Path(project_dir)
    ensure_project_directories(pdir)
    pjson = pdir / "project.json"
    if not pjson.exists():
        raise FileNotFoundError(f"project.json tidak ditemukan di {pdir}")
    meta = json.loads(pjson.read_text(encoding="utf-8"))
    meta["project_dir"] = str(pdir)

    # Portable fallback if project.json stores solver paths from another laptop
    repo_root = Path(__file__).resolve().parent
    fallback_amodel = str(repo_root / "solvers" / "amodel.f")
    fallback_elas = str(repo_root / "solvers" / "elas3d_mpi.f")
    if "amodel_tpl" in meta and (not meta["amodel_tpl"] or not Path(str(meta["amodel_tpl"])).is_file()):
        if Path(fallback_amodel).is_file():
            meta["amodel_tpl"] = fallback_amodel
    if "elas_tpl" in meta and (not meta["elas_tpl"] or not Path(str(meta["elas_tpl"])).is_file()):
        if Path(fallback_elas).is_file():
            meta["elas_tpl"] = fallback_elas
    if "palabos_bin" in meta and (not meta["palabos_bin"] or not Path(str(meta["palabos_bin"])).is_file()):
        detected = auto_detect_palabos(repo_root)
        if detected:
            meta["palabos_bin"] = detected
    return meta


def save_project(project_dir: str | Path, meta: dict[str, Any]) -> dict[str, Any]:
    pdir = Path(project_dir)
    ensure_project_directories(pdir)
    meta["project_dir"] = str(pdir)
    meta["updated_at"] = _utc_now_iso()
    (pdir / "project.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def verify_project_gates(project_dir: str | Path, sub_name: str | None = None) -> dict[str, Any]:
    """
    Strictly verifies 5-step completion against BOTH `project.json` and physical output files:
      - Step 1: `01_subvolumes/<sub_name>_pore_mask.npy` + `01_subvolumes/Data_<sub_name>.txt`
      - Step 2: Step 1 + `02_material/<sub_name>_material.json` + PSD/GSD CSVs
      - Step 3: Step 2 + ALL THREE physics solvers completed:
          * Resistivity (`03_physics/resistivity/<sub_name>/a.output.dat` & `result.json`)
          * Garboczi Elasticity (`03_physics/elasticity/<sub_name>/elas_output.out` & `result.json`)
          * Palabos Permeability (`03_physics/permeability/<sub_name>/palabos_log.txt` & `result.json`)
      - Step 4: Step 3 + `04_pnm/<sub_name>_pnm.json` + `05_paraview/<sub_name>_pnm_network.vtk`
      - Step 5: Unlocked once Step 4 is complete; marked completed once summary/VTI exported or visited.
    """
    pdir = Path(project_dir)
    try:
        meta = load_project(pdir)
    except Exception:
        meta = {}

    sub = sub_name or meta.get("active_sub") or "Sub_01"

    d01 = pdir / "01_subvolumes"
    d02 = pdir / "02_material"
    d03_res = pdir / "03_physics" / "resistivity" / sub
    d03_elas = pdir / "03_physics" / "elasticity" / sub
    d03_perm = pdir / "03_physics" / "permeability" / sub
    d04 = pdir / "04_pnm"
    d05 = pdir / "05_paraview"

    step1_done = (d01 / f"{sub}_pore_mask.npy").exists() and (d01 / f"Data_{sub}.txt").exists()
    step2_done = (
        step1_done
        and (d02 / f"{sub}_material.json").exists()
        and (d02 / f"{sub}_psd.csv").exists()
        and (d02 / f"{sub}_gsd.csv").exists()
    )

    res_done = (d03_res / "a.output.dat").exists() and (d03_res / "result.json").exists()
    elas_done = (d03_elas / "elas_output.out").exists() and (d03_elas / "result.json").exists()
    perm_done = (d03_perm / "palabos_log.txt").exists() and (d03_perm / "result.json").exists()
    step3_done = step2_done and res_done and elas_done and perm_done

    step4_done = (
        step3_done
        and (d04 / f"{sub}_pnm.json").exists()
        and (d05 / f"{sub}_pnm_network.vtk").exists()
    )
    step5_done = step4_done and (
        bool(meta.get("step5_visited")) or (d05 / "project_summary.csv").exists()
    )

    unlocked = {
        1: True,
        2: step1_done,
        3: step2_done,
        4: step3_done,
        5: step4_done,
    }
    completed = {
        1: step1_done,
        2: step2_done,
        3: step3_done,
        4: step4_done,
        5: step5_done,
    }
    max_unlocked = max(k for k, v in unlocked.items() if v)
    n_completed = sum(1 for v in completed.values() if v)

    if n_completed == 5:
        progress_label = "5/5 Completed"
    elif n_completed == 0:
        progress_label = "Step 1/5 • Ready to Slice"
    else:
        progress_label = f"Step {min(5, n_completed + 1)}/5 ({n_completed}/5 Done)"

    return {
        "sub_name": sub,
        "unlocked": unlocked,
        "completed": completed,
        "solvers": {
            "resistivity": res_done,
            "elasticity": elas_done,
            "permeability": perm_done,
            "done_count": int(res_done) + int(elas_done) + int(perm_done),
        },
        "max_unlocked": max_unlocked,
        "completed_count": n_completed,
        "progress_label": progress_label,
    }


def list_projects(projects_root: str | Path) -> list[dict[str, Any]]:
    """Lists all v3.0 projects under `projects_root` enriched with live gate status."""
    root = Path(projects_root)
    if not root.exists():
        return []
    items: list[dict[str, Any]] = []
    for child in root.iterdir():
        if child.is_dir() and (child / "project.json").exists():
            try:
                meta = load_project(child)
                gates = verify_project_gates(child, meta.get("active_sub"))
                meta["_gates"] = gates
                items.append(meta)
            except Exception:
                continue
    # Sort: pinned first, then most recently updated descending
    items.sort(
        key=lambda m: (
            0 if m.get("pinned") else 1,
            m.get("updated_at", ""),
        ),
        reverse=False,
    )
    # Reverse updated_at within pinned groups
    pinned = sorted([m for m in items if m.get("pinned")], key=lambda x: x.get("updated_at", ""), reverse=True)
    unpinned = sorted([m for m in items if not m.get("pinned")], key=lambda x: x.get("updated_at", ""), reverse=True)
    return pinned + unpinned


def save_project_subvolume(
    project_dir: str | Path,
    sub_name: str,
    pore_mask: np.ndarray,
    voxel_um: float,
    gray_sub: np.ndarray | None = None,
    phase_zyx: np.ndarray | None = None,
    nphase: int = 2,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Saves sub-sample data directly into the v3.0 project auto-directory structure:
      - `01_subvolumes/<sub_name>_pore_mask.npy`
      - `01_subvolumes/<sub_name>_phase_vol.npy`
      - `01_subvolumes/Data_<sub_name>.txt` (Fortran 1-col F-order)
      - `01_subvolumes/<sub_name>_palabos.dat`
      - `05_paraview/<sub_name>_pore_mask.vti` (+ `_grayscale.vti`, `_m3phase.vti`)
    and updates `project.json`.
    """
    pdir = Path(project_dir)
    dirs = ensure_project_directories(pdir)
    d01 = dirs["01_subvolumes"]
    d05 = dirs["05_paraview"]

    nz, ny, nx = pore_mask.shape
    phi_pct = round(float(pore_mask.mean()) * 100.0, 3)

    np.save(d01 / f"{sub_name}_pore_mask.npy", pore_mask.astype(bool))

    if phase_zyx is None:
        phase_zyx = np.where(pore_mask, 2, 1).astype(np.uint8)
        nphase = 2
    np.save(d01 / f"{sub_name}_phase_vol.npy", phase_zyx.astype(np.uint8))

    export_m3phase_txt(phase_zyx, d01 / f"Data_{sub_name}.txt", fmt="1col_fortran")
    write_palabos_dat(pore_mask, d01 / f"{sub_name}_palabos.dat")
    write_vti(
        pore_mask.astype(np.uint8),
        d05 / f"{sub_name}_pore_mask.vti",
        voxel_um=voxel_um,
        array_name="pore_mask",
    )
    if nphase >= 3:
        write_vti(
            phase_zyx.astype(np.uint8),
            d05 / f"{sub_name}_m3phase.vti",
            voxel_um=voxel_um,
            array_name="m3phase_id",
        )
    if gray_sub is not None:
        np.save(d01 / f"{sub_name}_gray.npy", gray_sub)
        write_vti(
            gray_sub,
            d05 / f"{sub_name}_grayscale.vti",
            voxel_um=voxel_um,
            array_name="grayscale",
        )

    meta = load_project(pdir)
    sub_dict = meta.setdefault("subsamples", {}).get(sub_name, {})
    sub_dict.update({
        "sub_name": sub_name,
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "voxel_um": float(voxel_um),
        "nphase": int(nphase),
        "porosity_binary_pct": phi_pct,
    })
    if extra_summary:
        sub_dict.update(extra_summary)
    meta["subsamples"][sub_name] = sub_dict
    meta["active_sub"] = sub_name
    save_project(pdir, meta)
    return sub_dict


def update_project_subsample_metrics(
    project_dir: str | Path,
    sub_name: str,
    updates: dict[str, Any],
) -> dict[str, Any]:
    """Merges computed material, physics, or PNM metrics into `project.json['subsamples'][sub_name]`."""
    meta = load_project(project_dir)
    sub_dict = meta.setdefault("subsamples", {}).get(sub_name, {"sub_name": sub_name})
    sub_dict.update(updates)
    meta["subsamples"][sub_name] = sub_dict
    save_project(project_dir, meta)
    return sub_dict


def load_studio_settings(
    settings_path: str | Path,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Loads local studio settings with 100% portable relative defaults under `base_dir / solvers/`
    and `auto_detect_palabos()`. Automatically falls back to bundled templates / local projects
    if a saved setting came from another laptop and no longer exists on this machine.
    """
    sp = Path(settings_path)
    base = Path(base_dir).resolve() if base_dir is not None else sp.parent.resolve()

    default_amodel = str(base / "solvers" / "amodel.f")
    default_elas = str(base / "solvers" / "elas3d_mpi.f")
    default_projects = str(base / "projects")
    detected_palabos = auto_detect_palabos(base)

    settings: dict[str, Any] = {
        "projects_root": default_projects,
        "amodel_tpl": default_amodel,
        "elas_tpl": default_elas,
        "palabos_bin": detected_palabos,
        "n_cores": 4,
    }
    if sp.exists():
        try:
            saved = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                settings.update(saved)
        except Exception:
            pass

    # Portable fallback if saved paths came from another laptop and do not exist locally
    if not settings.get("amodel_tpl") or not Path(str(settings["amodel_tpl"])).is_file():
        if Path(default_amodel).is_file():
            settings["amodel_tpl"] = default_amodel

    if not settings.get("elas_tpl") or not Path(str(settings["elas_tpl"])).is_file():
        if Path(default_elas).is_file():
            settings["elas_tpl"] = default_elas

    if not settings.get("palabos_bin") or not Path(str(settings["palabos_bin"])).is_file():
        if detected_palabos:
            settings["palabos_bin"] = detected_palabos

    proot_str = str(settings.get("projects_root") or "").strip()
    if not proot_str:
        settings["projects_root"] = default_projects
    else:
        pr_path = Path(proot_str)
        try:
            pr_path.mkdir(parents=True, exist_ok=True)
        except Exception:
            settings["projects_root"] = default_projects

    return settings


def save_studio_settings(settings_path: str | Path, settings: dict[str, Any]) -> None:
    sp = Path(settings_path)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(settings, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Universal Folder Scanners & Lazy Volume Slicing
# ---------------------------------------------------------------------------

def natural_sort_key(value: str | Path) -> list[int | str]:
    """Natural alphanumeric key so slice_2.bmp sorts before slice_10.bmp."""
    name = value.name if isinstance(value, Path) else str(value)
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _pil_to_uint8_2d(img: Image.Image) -> np.ndarray:
    """Converts any 2D PIL Image frame (P, L, 1, RGB, RGBA, I;16, F) into a 2D uint8 array."""
    if img.mode == "L":
        return np.asarray(img, dtype=np.uint8)
    if img.mode in ("1", "P", "RGB", "RGBA", "LA"):
        return np.asarray(img.convert("L"), dtype=np.uint8)
    arr = np.asarray(img)
    if arr.ndim == 3:
        arr = arr[..., 0]
    if arr.dtype == np.uint8:
        return arr
    if arr.dtype == np.uint16:
        amax = int(arr.max())
        if amax <= 255:
            return arr.astype(np.uint8)
        amin = int(arr.min())
        if amax == amin:
            return np.zeros(arr.shape, dtype=np.uint8)
        scaled = (arr.astype(np.float32) - amin) / float(amax - amin) * 255.0
        return np.clip(scaled, 0, 255).astype(np.uint8)
    arr_f = arr.astype(np.float32)
    amin, amax = float(np.nanmin(arr_f)), float(np.nanmax(arr_f))
    if amax <= amin:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr_f - amin) / (amax - amin) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def scan_image_sequence_folder(folder_path: str | Path, prefix_filter: str = "") -> dict[str, Any]:
    """
    Scans a folder for 2D slice sequences (.bmp, .tif, .tiff, .png) or a multi-page 3D TIFF.
    Reads ONLY the first image header (and 1 sample frame for intensity inspection)
    without loading the full 3D stack into RAM.
    """
    folder = Path(windows_to_wsl_path(str(folder_path)))
    if not folder.exists() or not folder.is_dir():
        return {"valid": False, "error": f"Folder tidak ditemukan: {folder}"}

    prefix_low = prefix_filter.strip().lower()
    files = [
        p for p in folder.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in IMAGE_EXTENSIONS
        and (not prefix_low or p.name.lower().startswith(prefix_low))
    ]
    files.sort(key=natural_sort_key)

    if not files:
        return {
            "valid": False,
            "error": f"Tidak ada file gambar (.bmp/.tif/.tiff/.png) di {folder}",
        }

    try:
        with Image.open(files[0]) as im0:
            nx_orig, ny_orig = im0.size
            mode = im0.mode
            n_frames = int(getattr(im0, "n_frames", 1))
    except Exception as exc:
        return {"valid": False, "error": f"Gagal membaca header gambar {files[0].name}: {exc}"}

    is_multipage = len(files) == 1 and n_frames > 1
    nz_orig = n_frames if is_multipage else len(files)
    total_bytes = sum(p.stat().st_size for p in files)

    sample_unique: list[int] = []
    try:
        if is_multipage:
            with Image.open(files[0]) as im_mid:
                im_mid.seek(nz_orig // 2)
                arr_mid = _pil_to_uint8_2d(im_mid)
        else:
            with Image.open(files[len(files) // 2]) as im_mid:
                arr_mid = _pil_to_uint8_2d(im_mid)
        uniq = np.unique(arr_mid)
        sample_unique = [int(v) for v in uniq[:12]]
        is_binary_like = len(uniq) <= 4
    except Exception:
        is_binary_like = False

    ext_counts: dict[str, int] = {}
    for p in files:
        ext = p.suffix.lower()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1

    return {
        "valid": True,
        "folder": str(folder),
        "files": files,
        "is_multipage_tiff": is_multipage,
        "dims": (int(nx_orig), int(ny_orig), int(nz_orig)),
        "mode": mode,
        "n_files": len(files),
        "first_name": files[0].name,
        "last_name": files[-1].name,
        "ext_summary": ", ".join(f"{k} ({v})" for k, v in sorted(ext_counts.items())),
        "total_disk_mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "is_binary_like": is_binary_like,
        "sample_unique": sample_unique,
    }


def scan_raw_folder(folder_path: str | Path) -> dict[str, Any]:
    """Scans a folder for 3D .raw volume files and infers possible cubic dimensions from byte size."""
    folder = Path(windows_to_wsl_path(str(folder_path)))
    if not folder.exists() or not folder.is_dir():
        return {"valid": False, "error": f"Folder tidak ditemukan: {folder}", "files": []}

    raw_files = [
        p for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() == ".raw"
    ]
    raw_files.sort(key=natural_sort_key)
    if not raw_files:
        return {"valid": False, "error": f"Tidak ada file .raw di {folder}", "files": []}

    items: list[dict[str, Any]] = []
    for p in raw_files:
        sz = p.stat().st_size
        inferred: dict[str, int | None] = {}
        for dt_name, bpp in (("uint8", 1), ("uint16", 2), ("float32", 4)):
            if sz % bpp == 0:
                nvox = sz // bpp
                cube_n = int(round(nvox ** (1.0 / 3.0)))
                inferred[dt_name] = cube_n if (cube_n > 0 and cube_n ** 3 == nvox) else None
            else:
                inferred[dt_name] = None
        items.append({
            "name": p.name,
            "path": p,
            "size_bytes": sz,
            "size_mb": round(sz / (1024.0 * 1024.0), 2),
            "inferred_cube": inferred,
        })

    return {"valid": True, "folder": str(folder), "files": items}


def crop_image_sequence_lazy(
    files: list[Path],
    x0: int,
    y0: int,
    z0: int,
    nx: int,
    ny: int,
    nz: int,
    is_multipage_tiff: bool = False,
) -> np.ndarray:
    """
    Lazily reads ONLY slices [z0 : z0 + nz] and crops [y0 : y0 + ny, x0 : x0 + nx].
    Returns uint8 3D numpy array of shape (nz, ny, nx).
    """
    vol = np.empty((nz, ny, nx), dtype=np.uint8)
    if is_multipage_tiff:
        with Image.open(files[0]) as im:
            for k in range(nz):
                im.seek(z0 + k)
                slc = _pil_to_uint8_2d(im)
                vol[k] = slc[y0 : y0 + ny, x0 : x0 + nx]
    else:
        selected = files[z0 : z0 + nz]
        for k, fp in enumerate(selected):
            with Image.open(fp) as im:
                slc = _pil_to_uint8_2d(im)
                vol[k] = slc[y0 : y0 + ny, x0 : x0 + nx]
    return vol


def open_raw_memmap(
    raw_path: str | Path,
    dims: tuple[int, int, int] = (1000, 1000, 1000),
    dtype: str = "uint8",
) -> np.memmap:
    """Opens a 3D .raw volume via memmap in (nz, ny, nx) C-order."""
    nx_orig, ny_orig, nz_orig = int(dims[0]), int(dims[1]), int(dims[2])
    return np.memmap(str(raw_path), dtype=np.dtype(dtype), mode="r", shape=(nz_orig, ny_orig, nx_orig))


def crop_raw_subvolume(
    raw_path: str | Path,
    x0: int,
    y0: int,
    z0: int,
    nx: int = 100,
    ny: int | None = None,
    nz: int | None = None,
    dims: tuple[int, int, int] = (1000, 1000, 1000),
    dtype: str = "uint8",
) -> np.ndarray:
    """Crops a (nz, ny, nx) subvolume from a memory-mapped .raw file as a uint8 RAM array."""
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    mm = open_raw_memmap(raw_path, dims=dims, dtype=dtype)
    sub = np.array(mm[z0 : z0 + nz, y0 : y0 + ny, x0 : x0 + nx], copy=True)
    if sub.dtype == np.uint8:
        return sub
    smin, smax = float(np.nanmin(sub)), float(np.nanmax(sub))
    if smax <= smin:
        return np.zeros(sub.shape, dtype=np.uint8)
    if smax <= 255.0 and smin >= 0.0 and np.issubdtype(sub.dtype, np.integer):
        return sub.astype(np.uint8)
    scaled = (sub.astype(np.float32) - smin) / (smax - smin) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def crop_subvolume(
    raw_path: str | Path,
    x0: int,
    y0: int,
    z0: int,
    size: int = 100,
    dims: tuple[int, int, int] = (1000, 1000, 1000),
    dtype: str = "uint8",
) -> np.ndarray:
    """Backward-compatible cubic raw subvolume cropper."""
    return crop_raw_subvolume(raw_path, x0, y0, z0, nx=size, ny=size, nz=size, dims=dims, dtype=dtype)


def compute_volume_telemetry(
    orig_dims: tuple[int, int, int],
    sub_dims: tuple[int, int, int],
    origin: tuple[int, int, int],
    voxel_um: float,
    bytes_per_voxel: int = 1,
) -> dict[str, Any]:
    """Computes full geometry, slice-range, and RAM telemetry comparing original stack vs sub-volume."""
    nx_o, ny_o, nz_o = int(orig_dims[0]), int(orig_dims[1]), int(orig_dims[2])
    nx_s, ny_s, nz_s = int(sub_dims[0]), int(sub_dims[1]), int(sub_dims[2])
    x0, y0, z0 = int(origin[0]), int(origin[1]), int(origin[2])

    orig_voxels = max(1, nx_o * ny_o * nz_o)
    sub_voxels = max(1, nx_s * ny_s * nz_s)
    sub_pct = (sub_voxels / orig_voxels) * 100.0

    orig_mm = (nx_o * voxel_um / 1000.0, ny_o * voxel_um / 1000.0, nz_o * voxel_um / 1000.0)
    sub_um = (nx_s * voxel_um, ny_s * voxel_um, nz_s * voxel_um)
    sub_mm = (sub_um[0] / 1000.0, sub_um[1] / 1000.0, sub_um[2] / 1000.0)

    orig_ram_mb = (orig_voxels * bytes_per_voxel) / (1024.0 * 1024.0)
    sub_ram_mb = (sub_voxels * 1) / (1024.0 * 1024.0)
    solver_est_mb = (sub_voxels * 160.0) / (1024.0 * 1024.0)

    return {
        "orig_dims": (nx_o, ny_o, nz_o),
        "sub_dims": (nx_s, ny_s, nz_s),
        "origin": (x0, y0, z0),
        "is_cube": (nx_s == ny_s == nz_s),
        "orig_voxels": orig_voxels,
        "sub_voxels": sub_voxels,
        "sub_pct": sub_pct,
        "orig_mm": orig_mm,
        "sub_um": sub_um,
        "sub_mm": sub_mm,
        "x_range": (x0, x0 + nx_s - 1),
        "y_range": (y0, y0 + ny_s - 1),
        "z_range": (z0, z0 + nz_s - 1),
        "orig_ram_mb": orig_ram_mb,
        "sub_ram_mb": sub_ram_mb,
        "solver_est_mb": solver_est_mb,
    }


# ---------------------------------------------------------------------------
# 2. Thresholding & Octave `m3phase` Multi-Phase Converter
# ---------------------------------------------------------------------------

def compute_otsu_threshold(gray: np.ndarray) -> int:
    """Computes global single Otsu threshold on an 8-bit grayscale array."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    bins = np.arange(256, dtype=np.float64)
    weight1 = np.cumsum(hist)
    weight2 = total - weight1
    mean1 = np.cumsum(hist * bins) / np.maximum(weight1, 1e-12)
    mean2 = (np.sum(hist * bins) - np.cumsum(hist * bins)) / np.maximum(weight2, 1e-12)
    between_var = weight1[:-1] * weight2[:-1] * (mean1[:-1] - mean2[:-1]) ** 2
    return int(np.argmax(between_var))


def compute_multi_otsu_thresholds(gray: np.ndarray, classes: int = 3) -> list[int]:
    """Computes Multi-Otsu thresholds (e.g. 2 thresholds for 3-phase segmentation) on uint8 volume."""
    uniq = np.unique(gray)
    if len(uniq) < classes:
        return [85, 170] if classes == 3 else [128]
    if _sk_multiotsu is not None:
        try:
            th = _sk_multiotsu(gray, classes=classes)
            return [int(x) for x in th]
        except Exception:
            pass
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    p = hist.astype(np.float64)
    total = p.sum()
    if total <= 0:
        return [85, 170]
    p /= total
    bins = np.arange(256, dtype=np.float64)
    P = np.cumsum(p)
    S = np.cumsum(p * bins)
    best_var = -1.0
    best_t1, best_t2 = 85, 170
    for t1 in range(1, 254):
        w0 = P[t1]
        if w0 <= 1e-12:
            continue
        m0 = S[t1] / w0
        w1_arr = P[t1 + 1 : 255] - w0
        w2_arr = 1.0 - P[t1 + 1 : 255]
        valid = (w1_arr > 1e-12) & (w2_arr > 1e-12)
        if not np.any(valid):
            continue
        m1_arr = (S[t1 + 1 : 255] - S[t1]) / np.maximum(w1_arr, 1e-12)
        m2_arr = (S[255] - S[t1 + 1 : 255]) / np.maximum(w2_arr, 1e-12)
        mt = S[255]
        var_arr = w0 * (m0 - mt) ** 2 + w1_arr * (m1_arr - mt) ** 2 + w2_arr * (m2_arr - mt) ** 2
        var_arr = np.where(valid, var_arr, -1.0)
        idx = int(np.argmax(var_arr))
        if var_arr[idx] > best_var:
            best_var = float(var_arr[idx])
            best_t1 = t1
            best_t2 = t1 + 1 + idx
    return [best_t1, best_t2]


def to_pore_mask(binary_vol: np.ndarray, pore_is_zero: bool = True, threshold: int | None = None) -> np.ndarray:
    """Converts raw binary or grayscale volume into boolean mask where True = Pore, False = Solid."""
    if threshold is not None:
        return (binary_vol < threshold) if pore_is_zero else (binary_vol >= threshold)
    if pore_is_zero:
        return binary_vol == 0
    return binary_vol > 0


def build_m3phase_volume(
    pore_mask: np.ndarray,
    mode: str = "2phase_matrix1_pore2",
    gray_vol: np.ndarray | None = None,
    rim_voxels: int = 1,
    pore_is_dark: bool = True,
    custom_thresholds: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Converts a 3D binary mask (and optional grayscale volume) into an Octave `m3phase` / NIST Fortran
    1-based integer phase array `phase_zyx` of shape (nz, ny, nx).
    """
    if mode == "2phase_matrix1_pore2":
        nphase = 2
        phase_zyx = np.where(pore_mask, 2, 1).astype(np.uint8)
        legend = {1: "Solid Matrix", 2: "Pore Fluid"}
        extra: dict[str, Any] = {}
    elif mode == "2phase_pore1_matrix2":
        nphase = 2
        phase_zyx = np.where(pore_mask, 1, 2).astype(np.uint8)
        legend = {1: "Pore Fluid", 2: "Solid Matrix"}
        extra = {}
    elif mode == "3phase_morph_rim":
        nphase = 3
        iters = max(1, int(rim_voxels))
        dilated = ndimage.binary_dilation(pore_mask, iterations=iters)
        rim_mask = dilated & (~pore_mask)
        phase_zyx = np.ones(pore_mask.shape, dtype=np.uint8)
        phase_zyx[rim_mask] = 2
        phase_zyx[pore_mask] = 3
        legend = {1: "Solid Matrix", 2: f"Cement / Clay Rim ({iters} vox)", 3: "Pore Fluid"}
        extra = {"rim_voxels": iters}
    elif mode == "3phase_multi_otsu":
        nphase = 3
        if gray_vol is None:
            raise ValueError("Mode 3-Phase Multi-Otsu membutuhkan volume Grayscale.")
        if custom_thresholds is not None:
            t1, t2 = sorted([int(custom_thresholds[0]), int(custom_thresholds[1])])
        else:
            t1, t2 = compute_multi_otsu_thresholds(gray_vol, classes=3)
        phase_zyx = np.ones(gray_vol.shape, dtype=np.uint8)
        if pore_is_dark:
            phase_zyx[(gray_vol >= t1) & (gray_vol < t2)] = 2
            phase_zyx[gray_vol < t1] = 3
        else:
            phase_zyx[(gray_vol >= t1) & (gray_vol < t2)] = 2
            phase_zyx[gray_vol >= t2] = 3
        legend = {
            1: "Solid Matrix",
            2: f"Transition / Clay Rim (T={t1}..{t2})",
            3: "Pore Space",
        }
        extra = {"thresholds": [int(t1), int(t2)]}
    elif mode == "3phase_octave_ms3phase":
        nphase = 3
        src = gray_vol if gray_vol is not None else np.where(pore_mask, 255, 0).astype(np.uint8)
        phase_zyx = np.full(src.shape, 3, dtype=np.uint8)
        phase_zyx[src <= 15] = 1
        phase_zyx[src >= 240] = 2
        legend = {1: "Matrix (px=0)", 2: "Primary Pore (px=255)", 3: "Gray / 2nd Fluid (px=127/128)"}
        extra = {}
    else:
        raise ValueError(f"Unknown m3phase mode: {mode}")

    total = max(1, phase_zyx.size)
    counts = {p: int(np.sum(phase_zyx == p)) for p in range(1, nphase + 1)}
    fractions_pct = {p: round(counts[p] / total * 100.0, 3) for p in range(1, nphase + 1)}

    stats = {
        "mode": mode,
        "nphase": nphase,
        "legend": legend,
        "counts": counts,
        "fractions_pct": fractions_pct,
        **extra,
    }
    return phase_zyx, stats


def export_m3phase_txt(
    phase_zyx: np.ndarray,
    out_path: str | Path,
    fmt: str = "1col_fortran",
) -> Path:
    """
    Exports 3D phase volume `phase_zyx` (shape: nz, ny, nx) to ASCII text:
      - '1col_fortran': 1-column Fortran column-major (F-order on (nx, ny, nz): i=1..nx fastest, j=1..ny, k=1..nz)
      - '4col_ijk':     4-column `i j k phase` (1-based indices in F-order).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    phase_xyz = np.transpose(phase_zyx, (2, 1, 0))
    nx, ny, nz = phase_xyz.shape
    flat_f = phase_xyz.ravel(order="F").astype(np.int32)

    if fmt == "1col_fortran":
        np.savetxt(str(out_path), flat_f, fmt="%d")
    elif fmt == "4col_ijk":
        ii = np.tile(np.arange(1, nx + 1, dtype=np.int32), ny * nz)
        jj = np.tile(np.repeat(np.arange(1, ny + 1, dtype=np.int32), nx), nz)
        kk = np.repeat(np.arange(1, nz + 1, dtype=np.int32), nx * ny)
        table = np.column_stack((ii, jj, kk, flat_f))
        np.savetxt(str(out_path), table, fmt="%d %d %d %d")
    else:
        raise ValueError(f"Unsupported export format: {fmt}")
    return out_path


# ---------------------------------------------------------------------------
# 3. Standard Exporters: Fortran Data.txt, Palabos .dat, ParaView .vti & .vtk
# ---------------------------------------------------------------------------

def write_fortran_data_txt(pore_mask: np.ndarray, out_path: str | Path) -> Path:
    phase_zyx = np.where(pore_mask, 2, 1).astype(np.uint8)
    return export_m3phase_txt(phase_zyx, out_path, fmt="1col_fortran")


def write_palabos_dat(pore_mask: np.ndarray, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pal_xyz = np.transpose(np.where(pore_mask, 0, 1).astype(np.uint8), (2, 1, 0))
    np.savetxt(str(out_path), pal_xyz.ravel(order="C"), fmt="%d")
    return out_path


def write_vti(
    volume: np.ndarray,
    out_path: str | Path,
    voxel_um: float = 2.25,
    array_name: str = "phase",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nz, ny, nx = volume.shape
    if volume.dtype == np.bool_:
        arr = volume.astype(np.uint8)
        vtk_type = "UInt8"
    elif volume.dtype == np.uint8:
        arr = volume
        vtk_type = "UInt8"
    elif np.issubdtype(volume.dtype, np.integer):
        arr = volume.astype(np.int32)
        vtk_type = "Int32"
    else:
        arr = volume.astype(np.float32)
        vtk_type = "Float32"

    raw_bytes = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes()
    header_len = np.uint32(len(raw_bytes)).tobytes()
    encoded = base64.b64encode(header_len + raw_bytes).decode("ascii")

    xml = f"""<?xml version="1.0"?>
<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian">
  <ImageData WholeExtent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}" Origin="0 0 0" Spacing="{voxel_um} {voxel_um} {voxel_um}">
    <Piece Extent="0 {nx - 1} 0 {ny - 1} 0 {nz - 1}">
      <PointData Scalars="{array_name}">
        <DataArray type="{vtk_type}" Name="{array_name}" format="binary">
          {encoded}
        </DataArray>
      </PointData>
      <CellData/>
    </Piece>
  </ImageData>
</VTKFile>
"""
    out_path.write_text(xml, encoding="utf-8")
    return out_path


def load_txt_or_npy_volume(
    src_path: str | Path,
    nx: int,
    ny: int | None = None,
    nz: int | None = None,
) -> np.ndarray:
    src_p = Path(src_path)
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    if src_p.suffix.lower() == ".npy":
        return np.load(src_p)

    arr = np.loadtxt(src_p)
    if arr.ndim == 2 and arr.shape[1] >= 4:
        vol_xyz = np.zeros((nx, ny, nz), dtype=np.float32)
        ii = np.clip(arr[:, 0].astype(np.int64) - 1, 0, nx - 1)
        jj = np.clip(arr[:, 1].astype(np.int64) - 1, 0, ny - 1)
        kk = np.clip(arr[:, 2].astype(np.int64) - 1, 0, nz - 1)
        vol_xyz[ii, jj, kk] = arr[:, 3]
        if np.all(np.equal(np.mod(vol_xyz, 1), 0)):
            vol_xyz = vol_xyz.astype(np.uint8)
        return np.transpose(vol_xyz, (2, 1, 0))

    flat = arr.ravel()
    expected = nx * ny * nz
    if flat.size != expected:
        raise ValueError(
            f"Jumlah elemen file ({flat.size:,}) tidak cocok dengan nx*ny*nz = {nx}x{ny}x{nz} ({expected:,})."
        )
    if np.all(np.equal(np.mod(flat, 1), 0)):
        flat = flat.astype(np.uint8)
    return flat.reshape((nz, ny, nx), order="C")


def write_pnm_vtk(
    pore_coords_um: np.ndarray,
    pore_radii_um: np.ndarray,
    pore_coord_num: np.ndarray,
    throat_conns: np.ndarray,
    throat_radii_um: np.ndarray,
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pores = len(pore_coords_um)
    n_throats = len(throat_conns)

    lines = [
        "# vtk DataFile Version 3.0",
        "Pore Network Model (Geotom DRP Studio v3.0)",
        "ASCII",
        "DATASET POLYDATA",
        f"POINTS {n_pores} float",
    ]
    for x, y, z in pore_coords_um:
        lines.append(f"{x:.4f} {y:.4f} {z:.4f}")

    if n_throats > 0:
        lines.append(f"LINES {n_throats} {n_throats * 3}")
        for i, j in throat_conns:
            lines.append(f"2 {int(i)} {int(j)}")

    lines.append(f"POINT_DATA {n_pores}")
    lines.append("SCALARS pore_radius_um float 1")
    lines.append("LOOKUP_TABLE default")
    for r in pore_radii_um:
        lines.append(f"{float(r):.4f}")

    lines.append("SCALARS coordination_number int 1")
    lines.append("LOOKUP_TABLE default")
    for c in pore_coord_num:
        lines.append(f"{int(c)}")

    if n_throats > 0:
        lines.append(f"CELL_DATA {n_throats}")
        lines.append("SCALARS throat_radius_um float 1")
        lines.append("LOOKUP_TABLE default")
        for r in throat_radii_um:
            lines.append(f"{float(r):.4f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# 4. Pore Modeling Variations & Legacy Sub-Sample Bundle Persistence
# ---------------------------------------------------------------------------

def apply_pore_variation(
    pore_mask: np.ndarray,
    variation_type: str,
    iterations: int = 1,
    fracture_plane: str = "XY (Normal Z)",
    fracture_aperture: int = 2,
    fracture_pos_pct: int = 50,
) -> tuple[np.ndarray, str]:
    iters = max(1, int(iterations))
    nz, ny, nx = pore_mask.shape

    if variation_type == "Dissolution (Pore Dilation)":
        out = ndimage.binary_dilation(pore_mask, iterations=iters)
        desc = f"Dissolution / Dilation (+{iters} vox)"
    elif variation_type == "Cementation (Pore Erosion)":
        out = ndimage.binary_erosion(pore_mask, iterations=iters)
        desc = f"Cementation / Erosion (-{iters} vox)"
    elif variation_type == "Morphological Opening":
        out = ndimage.binary_opening(pore_mask, iterations=iters)
        desc = f"Morphological Opening ({iters} vox)"
    elif variation_type == "Morphological Closing":
        out = ndimage.binary_closing(pore_mask, iterations=iters)
        desc = f"Morphological Closing ({iters} vox)"
    elif variation_type == "Synthetic Planar Micro-Fracture":
        out = pore_mask.copy()
        ap = max(1, int(fracture_aperture))
        pos_frac = np.clip(fracture_pos_pct / 100.0, 0.05, 0.95)
        if "Normal X" in fracture_plane or fracture_plane.upper() == "X":
            c = int(round(pos_frac * (nx - 1)))
            i0, i1 = max(0, c - ap // 2), min(nx, c - ap // 2 + ap)
            out[:, :, i0:i1] = True
            plane_tag = f"YZ-plane (⊥X@{c}, ap={ap}vox)"
        elif "Normal Y" in fracture_plane or fracture_plane.upper() == "Y":
            c = int(round(pos_frac * (ny - 1)))
            j0, j1 = max(0, c - ap // 2), min(ny, c - ap // 2 + ap)
            out[:, j0:j1, :] = True
            plane_tag = f"XZ-plane (⊥Y@{c}, ap={ap}vox)"
        else:
            c = int(round(pos_frac * (nz - 1)))
            k0, k1 = max(0, c - ap // 2), min(nz, c - ap // 2 + ap)
            out[k0:k1, :, :] = True
            plane_tag = f"XY-plane (⊥Z@{c}, ap={ap}vox)"
        desc = f"Micro-Fracture {plane_tag}"
    else:
        raise ValueError(f"Unknown variation_type: {variation_type}")

    return out.astype(bool), desc


def save_subvolume_bundle(
    sub_dir: str | Path,
    sub_name: str,
    pore_mask: np.ndarray,
    voxel_um: float,
    gray_sub: np.ndarray | None = None,
    phase_zyx: np.ndarray | None = None,
    nphase: int = 2,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Backward-compatible single-folder bundle exporter."""
    sdir = Path(sub_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    pv_dir = sdir / "paraview"
    pv_dir.mkdir(exist_ok=True)

    nz, ny, nx = pore_mask.shape
    phi_pct = round(float(pore_mask.mean()) * 100.0, 3)
    np.save(sdir / "pore_mask.npy", pore_mask.astype(bool))

    if phase_zyx is None:
        phase_zyx = np.where(pore_mask, 2, 1).astype(np.uint8)
        nphase = 2
    np.save(sdir / "phase_vol.npy", phase_zyx.astype(np.uint8))

    export_m3phase_txt(phase_zyx, sdir / f"Data_{sub_name}.txt", fmt="1col_fortran")
    write_palabos_dat(pore_mask, sdir / f"{sub_name}_palabos.dat")
    write_vti(pore_mask.astype(np.uint8), pv_dir / f"{sub_name}_pore_mask.vti", voxel_um=voxel_um, array_name="pore_mask")
    if nphase >= 3:
        write_vti(phase_zyx.astype(np.uint8), pv_dir / f"{sub_name}_m3phase.vti", voxel_um=voxel_um, array_name="m3phase_id")
    if gray_sub is not None:
        np.save(sdir / "gray_sub.npy", gray_sub)
        write_vti(gray_sub, pv_dir / f"{sub_name}_grayscale.vti", voxel_um=voxel_um, array_name="grayscale")

    summary_path = sdir / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    summary.update({
        "sub_name": sub_name,
        "nx": int(nx),
        "ny": int(ny),
        "nz": int(nz),
        "size": int(nx) if (nx == ny == nz) else f"{nx}x{ny}x{nz}",
        "voxel_um": float(voxel_um),
        "nphase": int(nphase),
        "porosity_binary_pct": phi_pct,
    })
    if extra_summary:
        summary.update(extra_summary)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 5. Material Analysis: Porosity, PSD, GSD
# ---------------------------------------------------------------------------

def _connected_percolating_mask(pore_mask: np.ndarray, axis: int = 2) -> np.ndarray:
    labeled, n_feat = ndimage.label(pore_mask)
    if n_feat == 0:
        return np.zeros_like(pore_mask, dtype=bool)
    slc0 = [slice(None)] * 3
    slc1 = [slice(None)] * 3
    slc0[axis] = 0
    slc1[axis] = -1
    face0 = set(np.unique(labeled[tuple(slc0)])) - {0}
    face1 = set(np.unique(labeled[tuple(slc1)])) - {0}
    perc_labels = face0.intersection(face1)
    if not perc_labels:
        return np.zeros_like(pore_mask, dtype=bool)
    return np.isin(labeled, list(perc_labels))


def _watershed_regions(mask: np.ndarray, min_peak_dist: int = 3) -> tuple[np.ndarray, np.ndarray]:
    dist = ndimage.distance_transform_edt(mask)
    if dist.max() <= 0:
        return np.zeros(mask.shape, dtype=np.int32), dist

    smooth = ndimage.gaussian_filter(dist, sigma=0.8)
    footprint = np.ones((2 * min_peak_dist + 1,) * 3, dtype=bool)
    local_max = (smooth == ndimage.maximum_filter(smooth, footprint=footprint)) & mask & (dist >= 1.0)
    markers, n_markers = ndimage.label(local_max)
    if n_markers == 0:
        markers, _ = ndimage.label(mask)
        return markers.astype(np.int32), dist

    _, nearest_idx = ndimage.distance_transform_edt(markers == 0, return_indices=True)
    labels = markers[tuple(nearest_idx)] * mask.astype(np.int32)
    return labels.astype(np.int32), dist


def analyze_material(pore_mask: np.ndarray, voxel_um: float = 2.25) -> dict[str, Any]:
    total_voxels = max(1, pore_mask.size)
    pore_voxels = int(pore_mask.sum())
    porosity_total = pore_voxels / total_voxels

    perc_x = _connected_percolating_mask(pore_mask, axis=2)
    perc_y = _connected_percolating_mask(pore_mask, axis=1)
    perc_z = _connected_percolating_mask(pore_mask, axis=0)
    perc_any = perc_x | perc_y | perc_z
    porosity_eff = float(perc_any.sum()) / total_voxels
    porosity_iso = max(0.0, porosity_total - porosity_eff)

    pore_labels, pore_edt = _watershed_regions(pore_mask, min_peak_dist=2)
    pore_counts = np.bincount(pore_labels.ravel())[1:]
    pore_counts = pore_counts[pore_counts > 0]
    pore_vols_um3 = pore_counts * (voxel_um ** 3)
    pore_diams_um = (6.0 * pore_vols_um3 / np.pi) ** (1.0 / 3.0) if len(pore_counts) else np.array([])

    solid_mask = ~pore_mask
    grain_labels, _ = _watershed_regions(solid_mask, min_peak_dist=3)
    grain_counts = np.bincount(grain_labels.ravel())[1:]
    grain_counts = grain_counts[grain_counts > 0]
    grain_vols_um3 = grain_counts * (voxel_um ** 3)
    grain_diams_um = (6.0 * grain_vols_um3 / np.pi) ** (1.0 / 3.0) if len(grain_counts) else np.array([])

    return {
        "porosity_total_pct": round(porosity_total * 100.0, 3),
        "porosity_eff_pct": round(porosity_eff * 100.0, 3),
        "porosity_iso_pct": round(porosity_iso * 100.0, 3),
        "porosity_perc_x_pct": round(float(perc_x.sum()) / total_voxels * 100.0, 3),
        "porosity_perc_y_pct": round(float(perc_y.sum()) / total_voxels * 100.0, 3),
        "porosity_perc_z_pct": round(float(perc_z.sum()) / total_voxels * 100.0, 3),
        "n_pores": int(len(pore_diams_um)),
        "psd_mean_um": round(float(np.mean(pore_diams_um)), 3) if len(pore_diams_um) else 0.0,
        "psd_median_um": round(float(np.median(pore_diams_um)), 3) if len(pore_diams_um) else 0.0,
        "psd_max_um": round(float(np.max(pore_diams_um)), 3) if len(pore_diams_um) else 0.0,
        "n_grains": int(len(grain_diams_um)),
        "gsd_mean_um": round(float(np.mean(grain_diams_um)), 3) if len(grain_diams_um) else 0.0,
        "gsd_median_um": round(float(np.median(grain_diams_um)), 3) if len(grain_diams_um) else 0.0,
        "gsd_max_um": round(float(np.max(grain_diams_um)), 3) if len(grain_diams_um) else 0.0,
        "pore_diams_um": pore_diams_um,
        "grain_diams_um": grain_diams_um,
        "pore_labels": pore_labels,
        "pore_edt": pore_edt,
    }


# ---------------------------------------------------------------------------
# 6. Pore Network Model (PNM) Extraction
# ---------------------------------------------------------------------------

def extract_pnm(
    pore_mask: np.ndarray,
    voxel_um: float = 2.25,
    pore_labels: np.ndarray | None = None,
    pore_edt: np.ndarray | None = None,
) -> dict[str, Any]:
    if pore_labels is None or pore_edt is None or pore_labels.shape != pore_mask.shape:
        pore_labels, pore_edt = _watershed_regions(pore_mask, min_peak_dist=2)

    unique_ids = np.unique(pore_labels)
    unique_ids = unique_ids[unique_ids > 0]
    n_pores = len(unique_ids)
    if n_pores == 0:
        return {
            "n_pores": 0,
            "n_throats": 0,
            "mean_coord_num": 0.0,
            "max_coord_num": 0,
            "mean_pore_radius_um": 0.0,
            "mean_throat_radius_um": 0.0,
            "mean_throat_length_um": 0.0,
            "tortuosity_est": 0.0,
            "pore_coords_um": np.zeros((0, 3)),
            "pore_radii_um": np.zeros(0),
            "pore_coord_num": np.zeros(0, dtype=int),
            "throat_conns": np.zeros((0, 2), dtype=int),
            "throat_radii_um": np.zeros(0),
        }

    id_map = np.zeros(int(unique_ids.max()) + 1, dtype=np.int32)
    id_map[unique_ids] = np.arange(1, n_pores + 1, dtype=np.int32)
    labels = id_map[pore_labels]

    centroids_zyx = np.array(
        ndimage.center_of_mass(labels > 0, labels, index=np.arange(1, n_pores + 1))
    )
    if centroids_zyx.ndim == 1:
        centroids_zyx = centroids_zyx.reshape(1, 3)
    pore_coords_um = centroids_zyx[:, ::-1] * voxel_um

    counts = np.bincount(labels.ravel())[1:]
    pore_radii_um = ((3.0 * counts / (4.0 * np.pi)) ** (1.0 / 3.0)) * voxel_um

    throat_dict: dict[tuple[int, int], float] = {}
    for axis in range(3):
        slc_a = [slice(None)] * 3
        slc_b = [slice(None)] * 3
        slc_a[axis] = slice(0, -1)
        slc_b[axis] = slice(1, None)
        la = labels[tuple(slc_a)]
        lb = labels[tuple(slc_b)]
        diff = (la > 0) & (lb > 0) & (la != lb)
        if not np.any(diff):
            continue
        pairs_a = la[diff]
        pairs_b = lb[diff]
        da = pore_edt[tuple(slc_a)][diff]
        db = pore_edt[tuple(slc_b)][diff]
        r_local = 0.5 * (da + db) * voxel_um

        pmin = np.minimum(pairs_a, pairs_b) - 1
        pmax = np.maximum(pairs_a, pairs_b) - 1
        for i, j, r in zip(pmin.tolist(), pmax.tolist(), r_local.tolist()):
            key = (i, j)
            if key not in throat_dict or r > throat_dict[key]:
                throat_dict[key] = r

    throat_conns = (
        np.array(list(throat_dict.keys()), dtype=np.int32)
        if throat_dict
        else np.zeros((0, 2), dtype=np.int32)
    )
    throat_radii_um = (
        np.array(list(throat_dict.values()), dtype=np.float64) if throat_dict else np.zeros(0)
    )

    coord_num = np.zeros(n_pores, dtype=np.int32)
    if len(throat_conns) > 0:
        np.add.at(coord_num, throat_conns[:, 0], 1)
        np.add.at(coord_num, throat_conns[:, 1], 1)
        vecs = pore_coords_um[throat_conns[:, 1]] - pore_coords_um[throat_conns[:, 0]]
        throat_lengths = np.linalg.norm(vecs, axis=1)
        mean_throat_len = float(np.mean(throat_lengths))
        dx_abs = np.abs(vecs[:, 0])
        valid = dx_abs > 1e-6
        tortuosity_est = (
            float(np.median(throat_lengths[valid] / dx_abs[valid])) if np.any(valid) else 1.0
        )
    else:
        mean_throat_len = 0.0
        tortuosity_est = 0.0

    return {
        "n_pores": int(n_pores),
        "n_throats": int(len(throat_conns)),
        "mean_coord_num": round(float(np.mean(coord_num)), 3),
        "max_coord_num": int(np.max(coord_num)) if n_pores else 0,
        "mean_pore_radius_um": round(float(np.mean(pore_radii_um)), 3),
        "mean_throat_radius_um": round(float(np.mean(throat_radii_um)), 3)
        if len(throat_radii_um)
        else 0.0,
        "mean_throat_length_um": round(mean_throat_len, 3),
        "tortuosity_est": round(tortuosity_est, 3),
        "pore_coords_um": pore_coords_um,
        "pore_radii_um": pore_radii_um,
        "pore_coord_num": coord_num,
        "throat_conns": throat_conns,
        "throat_radii_um": throat_radii_um,
    }


# ---------------------------------------------------------------------------
# 7. Auto-Patchers for NIST `amodel.f` & Garboczi `elas3d_mpi.f`
# ---------------------------------------------------------------------------

def patch_amodel_fortran(
    template_path: str | Path,
    out_path: str | Path,
    nx: int = 100,
    ny: int = 100,
    nz: int = 100,
    input_file: str = "Data_sub.txt",
    output_file: str = "a.output.dat",
    sigma_solid: float = 0.0,
    sigma_pore: float = 1.0,
    nphase: int = 2,
    sigma_phase3: float | None = None,
    ex: float = 1.0,
    ey: float = 1.0,
    ez: float = 1.0,
    kmax: int = 40,
    ldemb: int = 50,
) -> tuple[Path, list[str]]:
    src = Path(template_path).read_text(encoding="latin1")
    ns = int(nx) * int(ny) * int(nz)
    nphase = int(nphase)
    changes: list[str] = []

    old_dim_match = re.search(r"real\s+u\((\d+)\)", src, re.IGNORECASE)
    if old_dim_match:
        old_ns = old_dim_match.group(1)
        if old_ns != str(ns):
            src = src.replace(f"({old_ns}", f"({ns}")
            changes.append(f"Static array allocation: `({old_ns})` -> `({ns})` (nx*ny*nz)")

    sig3 = float(sigma_pore if sigma_phase3 is None else sigma_phase3)
    lines = src.splitlines()
    new_lines: list[str] = []
    for idx, line in enumerate(lines, start=1):
        orig = line
        low = line.lower().strip()
        if low.startswith("open(9,"):
            line = f"        open(9,file='{input_file}')"
        elif low.startswith("open(7,"):
            line = f"        open(7,file='{output_file}')"
        elif re.match(r"^\s*nx\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nx={int(nx)}"
        elif re.match(r"^\s*ny\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ny={int(ny)}"
        elif re.match(r"^\s*nz\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nz={int(nz)}"
        elif re.match(r"^\s*nphase\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nphase={nphase}"
        elif re.match(r"^\s*sigma\(1,1,1\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(1,1,1)={sigma_solid:.6g}"
        elif re.match(r"^\s*sigma\(1,2,2\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(1,2,2)={sigma_solid:.6g}"
        elif re.match(r"^\s*sigma\(1,3,3\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(1,3,3)={sigma_solid:.6g}"
        elif re.match(r"^\s*sigma\(2,1,1\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(2,1,1)={sigma_pore:.6g}"
        elif re.match(r"^\s*sigma\(2,2,2\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(2,2,2)={sigma_pore:.6g}"
        elif re.match(r"^\s*sigma\(2,3,3\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(2,3,3)={sigma_pore:.6g}"
        elif nphase >= 3 and re.match(r"^\s*sigma\(3,1,1\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(3,1,1)={sig3:.6g}"
        elif nphase >= 3 and re.match(r"^\s*sigma\(3,2,2\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(3,2,2)={sig3:.6g}"
        elif nphase >= 3 and re.match(r"^\s*sigma\(3,3,3\)\s*=", line, re.IGNORECASE):
            line = f"      sigma(3,3,3)={sig3:.6g}"
        elif re.match(r"^\s*ex\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ex={ex:.6g}"
        elif re.match(r"^\s*ey\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ey={ey:.6g}"
        elif re.match(r"^\s*ez\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ez={ez:.6g}"
        elif re.match(r"^\s*kmax\s*=\s*\d+", line, re.IGNORECASE):
            line = f"        kmax={int(kmax)}"
        elif re.match(r"^\s*ldemb\s*=\s*\d+", line, re.IGNORECASE):
            line = f"        ldemb={int(ldemb)}"

        if line != orig:
            changes.append(f"Line {idx}: `{orig.strip()}` -> `{line.strip()}`")
        new_lines.append(line)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(new_lines) + "\n", encoding="latin1")
    return out_path, changes


def patch_elas3d_fortran(
    template_path: str | Path,
    out_path: str | Path,
    nx: int = 100,
    ny: int = 100,
    nz: int = 100,
    input_file: str = "Data_sub.txt",
    output_file: str = "elas_output.out",
    k_solid_gpa: float = 37.0,
    g_solid_gpa: float = 44.0,
    k_pore_gpa: float = 2.2,
    g_pore_gpa: float = 0.0,
    nphase: int = 2,
    phase_moduli: list[tuple[float, float]] | None = None,
    kmax: int = 20,
    ldemb: int = 50,
) -> tuple[Path, list[str]]:
    if phase_moduli is not None and len(phase_moduli) >= 2:
        mod_list = [(float(k), float(g)) for k, g in phase_moduli]
        nphase = len(mod_list)
    else:
        nphase = max(2, int(nphase))
        mod_list = [(float(k_solid_gpa), float(g_solid_gpa)), (float(k_pore_gpa), float(g_pore_gpa))]
        while len(mod_list) < nphase:
            mod_list.append((float(k_pore_gpa), float(g_pore_gpa)))

    lines = Path(template_path).read_text(encoding="latin1").splitlines()
    changes: list[str] = []
    new_lines: list[str] = []
    in_phasemod = False
    injected_phasemod = False

    for idx, line in enumerate(lines, start=1):
        orig = line
        low = line.lower().strip()
        if low.startswith("subroutine phasemod_init"):
            in_phasemod = True
        elif in_phasemod and low == "return":
            in_phasemod = False

        if re.match(r"^\s*nx\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nx={int(nx)}"
        elif re.match(r"^\s*ny\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ny={int(ny)}"
        elif re.match(r"^\s*nz\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nz={int(nz)}"
        elif re.match(r"^\s*nphase\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nphase={nphase}"
        elif re.match(r"^\s*open\s*\(\s*unit\s*=\s*9", line, re.IGNORECASE):
            line = f"            open (unit=9,file='{input_file}')"
        elif re.match(r"^\s*open\s*\(\s*unit\s*=\s*7", line, re.IGNORECASE):
            line = f"            open (unit=7,file='{output_file}')"
        elif re.match(r"^\s*kmax\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      kmax={int(kmax)}"
        elif re.match(r"^\s*ldemb\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ldemb={int(ldemb)}"
        elif in_phasemod and re.match(r"^\s*phasemod\s*\(\s*\d+\s*,\s*[12]\s*\)\s*=", line, re.IGNORECASE):
            if not injected_phasemod:
                block_lines = []
                for p_idx, (k_val, g_val) in enumerate(mod_list, start=1):
                    block_lines.append(f"      phasemod({p_idx},1)={k_val:.4f}d0")
                    block_lines.append(f"      phasemod({p_idx},2)={g_val:.4f}d0")
                injected_phasemod = True
                changes.append(
                    f"Line {idx} (`phasemod_init`): Set {nphase}-phase Garboczi moduli "
                    + ", ".join(
                        f"Phase {i} (K={kv:.2f}, G={gv:.2f} GPa)"
                        for i, (kv, gv) in enumerate(mod_list, start=1)
                    )
                )
                new_lines.extend(block_lines)
                continue
            else:
                changes.append(f"Line {idx}: `{orig.strip()}` -> commented (handled by {nphase}-phase block)")
                new_lines.append(f"c     {orig.strip()}")
                continue

        if line != orig:
            changes.append(f"Line {idx}: `{orig.strip()}` -> `{line.strip()}`")
        new_lines.append(line)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(new_lines) + "\n", encoding="latin1")
    return out_path, changes


# ---------------------------------------------------------------------------
# 8. Output Parsers & Simulation Runners
# ---------------------------------------------------------------------------

def parse_amodel_output(
    out_path: str | Path,
    sigma_pore: float = 1.0,
    porosity: float | None = None,
) -> dict[str, Any]:
    text = Path(out_path).read_text(encoding="latin1", errors="replace")
    nums = re.findall(
        r"currx\s*=\s*([0-9.eEdD+-]+).*?curry\s*=\s*([0-9.eEdD+-]+).*?currz\s*=\s*([0-9.eEdD+-]+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not nums:
        floats = re.findall(r"[-+]?\d+\.\d+[eE][-+]?\d+", text)
        if len(floats) >= 3:
            jx, jy, jz = [float(x) for x in floats[-3:]]
        else:
            return {"raw_tail": text[-800:]}
    else:
        jx, jy, jz = [float(x.replace("D", "E").replace("d", "e")) for x in nums[-1]]

    sigma_avg = (abs(jx) + abs(jy) + abs(jz)) / 3.0
    rho_avg = (1.0 / sigma_avg) if sigma_avg > 0 else float("inf")
    ff = (sigma_pore / sigma_avg) if (sigma_avg > 0 and sigma_pore > 0) else float("inf")
    m_exp = None
    if porosity and 0 < porosity < 1 and np.isfinite(ff) and ff > 0:
        m_exp = round(float(-np.log(ff) / np.log(porosity)), 3)

    return {
        "Jx_S_m": jx,
        "Jy_S_m": jy,
        "Jz_S_m": jz,
        "sigma_eff_S_m": round(sigma_avg, 6),
        "rho_eff_Ohm_m": round(rho_avg, 4) if np.isfinite(rho_avg) else None,
        "formation_factor_F": round(ff, 3) if np.isfinite(ff) else None,
        "cementation_m": m_exp,
    }


def parse_elas3d_output(
    out_path: str | Path,
    porosity: float | None = None,
    rho_solid_kgm3: float = 2650.0,
    rho_fluid_kgm3: float = 1000.0,
    phase_densities_kgm3: list[float] | None = None,
) -> dict[str, Any]:
    text = Path(out_path).read_text(encoding="latin1", errors="replace")

    def _find(pattern: str) -> float | None:
        m = re.findall(pattern, text, flags=re.IGNORECASE)
        return float(m[-1].replace("D", "E").replace("d", "e")) if m else None

    k_gpa = _find(r"bulk\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    g_gpa = _find(r"shear\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    e_gpa = _find(r"youngs?\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    nu = _find(r"poissons?\s+ratio\s*=\s*([0-9.eEdD+-]+)")

    vol_fracs = re.findall(
        r"Volume\s+fraction\s+of\s+phase\s+(\d+)\s+is\s+([0-9.eEdD+-]+)",
        text,
        flags=re.IGNORECASE,
    )

    res: dict[str, Any] = {
        "K_GPa": round(k_gpa, 4) if k_gpa is not None else None,
        "G_GPa": round(g_gpa, 4) if g_gpa is not None else None,
        "E_GPa": round(e_gpa, 4) if e_gpa is not None else None,
        "nu": round(nu, 4) if nu is not None else None,
    }

    rho_eff: float | None = None
    if vol_fracs and phase_densities_kgm3:
        acc = 0.0
        wsum = 0.0
        for p_str, vf_str in vol_fracs:
            p_idx = int(p_str) - 1
            vf = float(vf_str.replace("D", "E").replace("d", "e"))
            if 0 <= p_idx < len(phase_densities_kgm3):
                acc += vf * float(phase_densities_kgm3[p_idx])
                wsum += vf
        if wsum > 0:
            rho_eff = acc / wsum
    elif porosity is not None:
        rho_eff = (1.0 - porosity) * rho_solid_kgm3 + porosity * rho_fluid_kgm3

    if k_gpa is not None and g_gpa is not None and rho_eff is not None and rho_eff > 0:
        m_mod = max(0.0, (k_gpa + 4.0 / 3.0 * g_gpa) * 1e9)
        vp = float(np.sqrt(m_mod / rho_eff))
        vs = float(np.sqrt(max(0.0, g_gpa * 1e9) / rho_eff))
        res["rho_bulk_kgm3"] = round(rho_eff, 1)
        res["Vp_m_s"] = round(vp, 1)
        res["Vs_m_s"] = round(vs, 1)
        res["Vp_Vs_ratio"] = round(vp / vs, 3) if vs > 1e-6 else None
    return res


def parse_palabos_log(log_text: str, voxel_um: float = 2.25) -> dict[str, Any]:
    m = re.findall(r"Permeability\s*=\s*([0-9.eEdD+-]+)", log_text, flags=re.IGNORECASE)
    if not m:
        return {"k_LB_lu2": None, "k_mD": None}
    k_lb = float(m[-1])
    dx_m = voxel_um * 1e-6
    k_m2 = k_lb * (dx_m ** 2)
    k_md = k_m2 / 9.869233e-16
    return {
        "k_LB_lu2": round(k_lb, 6),
        "k_mD": round(k_md, 3),
        "k_Darcy": round(k_md / 1000.0, 6),
    }


def run_cmd(cmd: list[str], cwd: str | Path) -> tuple[int, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    return proc.returncode, proc.stdout

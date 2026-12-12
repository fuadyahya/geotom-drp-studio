"""
Core Digital Rock Physics (DRP) Engine for Geotom DRP Localhost Studio v2.0 (Universal Edition).

Supports:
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
        # Preserve dynamic range cleanly for 12-bit or 16-bit CT TIFFs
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
    folder = Path(folder_path)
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

    # Inspect a single middle slice to detect whether images are already binary / 3-phase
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
    folder = Path(folder_path)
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
    # Approximate FEM/MPI working memory (~160 bytes/voxel for double precision stiffness/displacement vectors)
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
        if classes == 3:
            return [85, 170]
        return [128]
    if _sk_multiotsu is not None:
        try:
            th = _sk_multiotsu(gray, classes=classes)
            return [int(x) for x in th]
        except Exception:
            pass
    # Pure-NumPy exact 2-threshold Otsu fallback on 256-bin histogram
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

    Supported modes:
      - '2phase_matrix1_pore2': 1 = Solid Matrix, 2 = Pore (NIST standard)
      - '2phase_pore1_matrix2': 1 = Pore, 2 = Solid Matrix
      - '3phase_morph_rim':     1 = Solid Matrix, 2 = Interfacial Rim/Cement (morphological dilation), 3 = Pore
      - '3phase_multi_otsu':    1 = Solid Matrix, 2 = Intermediate Rim/Microporosity, 3 = Pore (via Multi-Otsu)
      - '3phase_octave_ms3phase': Octave ms3phase.m convention on discrete BMP intensities
                                  (0 -> 1 Matrix, 255 -> 2 Pore, 1..254 [127/128] -> 3 Secondary Fluid/Rim)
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
        # If volume is 100% solid or 100% pore, rim_mask could be empty; handled cleanly in stats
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
            # Darkest (< t1) = 3 (Pore), Mid ([t1, t2)) = 2 (Rim/Cement), Bright (>= t2) = 1 (Matrix)
            phase_zyx[(gray_vol >= t1) & (gray_vol < t2)] = 2
            phase_zyx[gray_vol < t1] = 3
        else:
            # Brightest (>= t2) = 3 (Pore), Mid ([t1, t2)) = 2 (Rim/Cement), Dark (< t1) = 1 (Matrix)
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
        # Exact ms3phase.m mapping: 0 -> 1 (Matrix), 255 -> 2 (Pore), 127/128 (or intermediate) -> 3 (Gray/Fluid2)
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
      - '1col_fortran': 1-column Fortran column-major (F-order on (nx, ny, nz): i=1..nx fastest, j=1..ny, k=1..nz),
                        directly compatible with NIST `amodel.f`, `elas3d_mpi.f`, and Octave `ms3phase.m`.
      - '4col_ijk':     4-column `i j k phase` (1-based indices in F-order).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert (nz, ny, nx) -> (nx, ny, nz) and flatten in explicit Fortran order ('F')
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
    """
    Writes 1-based 2-phase labels in Fortran F-order (i=1..nx fastest, j=1..ny, k=1..nz):
      Phase 1 = Solid Matrix
      Phase 2 = Pore Fluid
    """
    phase_zyx = np.where(pore_mask, 2, 1).astype(np.uint8)
    return export_m3phase_txt(phase_zyx, out_path, fmt="1col_fortran")


def write_palabos_dat(pore_mask: np.ndarray, out_path: str | Path) -> Path:
    """
    Writes Palabos 3D permeability geometry file:
      0 = Pore (Fluid)
      1 = Solid (Bounce-back wall)
    Palabos `permeability.cpp` loops `iX = 0..nx-1` over YZ slices `Box3D(iX,iX, 0,ny-1, 0,nz-1)`,
    so transposing (nz, ny, nx) -> (nx, ny, nz) and flattening C-order (`iX` outer, `iY` mid, `iZ` inner)
    works identically for both cubic and non-cubic `(nx, ny, nz)` volumes.
    """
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
    """
    Writes a ParaView-native VTK XML ImageData (.vti) file with physical spacing.
    Input volume shape is (nz, ny, nx). Supports both cubic and non-cubic grids.
    """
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

    # VTK ImageData PointData expects x fastest, then y, then z -> C-order of (nz, ny, nx)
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
    """
    Loads a 3D volume from `.npy`, 1-column Fortran `.txt`, or 4-column (`i j k phase`) `.txt`
    into standard `(nz, ny, nx)` array layout for ParaView `.vti` export.
    """
    src_p = Path(src_path)
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    if src_p.suffix.lower() == ".npy":
        return np.load(src_p)

    arr = np.loadtxt(src_p)
    if arr.ndim == 2 and arr.shape[1] >= 4:
        # 4-column (i j k phase) in 1-based Fortran coordinates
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
    # 1-column Fortran F-order on (nx, ny, nz) == C-order on (nz, ny, nx)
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
    """Writes a ParaView-native Legacy VTK PolyData (.vtk) file for the Pore Network Model."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pores = len(pore_coords_um)
    n_throats = len(throat_conns)

    lines = [
        "# vtk DataFile Version 3.0",
        "Pore Network Model (Geotom DRP Studio v2.0)",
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
# 4. Pore Modeling Variations & Sub-Sample Bundle Persistence
# ---------------------------------------------------------------------------

def apply_pore_variation(
    pore_mask: np.ndarray,
    variation_type: str,
    iterations: int = 1,
    fracture_plane: str = "XY (Normal Z)",
    fracture_aperture: int = 2,
    fracture_pos_pct: int = 50,
) -> tuple[np.ndarray, str]:
    """
    Generates a modified 3D boolean pore structure from `pore_mask` (shape: nz, ny, nx).
    Returns `(new_pore_mask, short_description)`.
    """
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
    """
    Saves a complete sub-sample bundle (`pore_mask.npy`, `phase_vol.npy`, `Data_<sub_name>.txt`,
    `<sub_name>_palabos.dat`, ParaView `.vti` files, and `summary.json`).
    """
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
    write_vti(
        pore_mask.astype(np.uint8),
        pv_dir / f"{sub_name}_pore_mask.vti",
        voxel_um=voxel_um,
        array_name="pore_mask",
    )
    if nphase >= 3:
        write_vti(
            phase_zyx.astype(np.uint8),
            pv_dir / f"{sub_name}_m3phase.vti",
            voxel_um=voxel_um,
            array_name="m3phase_id",
        )
    if gray_sub is not None:
        np.save(sdir / "gray_sub.npy", gray_sub)
        write_vti(
            gray_sub,
            pv_dir / f"{sub_name}_grayscale.vti",
            voxel_um=voxel_um,
            array_name="grayscale",
        )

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
# 5. Material Analysis: Porosity, PSD, GSD (Poin 3)
# ---------------------------------------------------------------------------

def _connected_percolating_mask(pore_mask: np.ndarray, axis: int = 2) -> np.ndarray:
    """Returns boolean mask of pores connecting opposite faces along `axis`."""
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
    """
    Fast pure-SciPy 3D marker-based watershed (EDT + local maxima + nearest-marker assignment)
    for separating individual pores or grains. Returns (labels, edt_distance).
    """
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
    """
    Computes material characterization metrics:
      - Total porosity, percolating (effective) porosity along X/Y/Z, isolated porosity
      - Pore Size Distribution (PSD): equivalent diameters in um
      - Grain Size Distribution (GSD): equivalent diameters in um
    """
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
# 6. Pore Network Model (PNM) Extraction (Poin 5)
# ---------------------------------------------------------------------------

def extract_pnm(
    pore_mask: np.ndarray,
    voxel_um: float = 2.25,
    pore_labels: np.ndarray | None = None,
    pore_edt: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extracts a 3D Pore Network Model (pore bodies, throats, coordination number, tortuosity)."""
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
    """
    Automatically patches NIST `amodel.f` for arbitrary (nx, ny, nz) dimensions
    and 2-phase or 3-phase electrical conductivity tensors.
    """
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
    """
    Automatically edits Garboczi `elas3d_mpi.f` for arbitrary non-cubic `(nx, ny, nz)` grids,
    `nphase` (2 or 3+), input/output filenames, `kmax`/`ldemb`, and safe `phasemod_init` assignments
    (preventing out-of-bounds writes into `phasemod(3,*)` when `nphase=2` and injecting all
    `1..nphase` bulk/shear moduli cleanly).
    """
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
            # Replace all active template phasemod(p, 1..2) assignments with exact 1..nphase block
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
                # Comment out leftover active phasemod lines from template so phasemod(3,*) never overflows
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
    """Parses `a.output.dat` for Jx, Jy, Jz, sigma_eff, rho_eff, Formation Factor F, and Archie m."""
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
    """Parses Garboczi `elas3d_mpi` output for K, G, E, nu, phase fractions, and computes Vp, Vs."""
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
    """Parses Palabos permeability stdout and converts k_LB (lu^2) to Darcy & mD."""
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
    """Runs a shell command in `cwd` and returns (returncode, combined_stdout_stderr)."""
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    return proc.returncode, proc.stdout

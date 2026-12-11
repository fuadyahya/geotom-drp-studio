"""
Core Digital Rock Physics (DRP) Engine for Geotomography Localhost Studio.
Supports:
- Memory-mapped 3D .raw subvolume cropping (zero RAM spike on 1000^3 volumes)
- Otsu thresholding & Poin 2 grayscale vs binary validation
- Material analysis (Poin 3): total/connected porosity, PSD, GSD (in um)
- Auto-patching & running amodel.f (Resistivity), elas3d_mpi.f (Elasticity), Palabos (Permeability)
- Pore Network Model (PNM) extraction (Poin 5)
- Native ParaView exporters (.vti XML ImageData & .vtk PolyData for PNM)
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
from scipy import ndimage


# ---------------------------------------------------------------------------
# 1. Raw Volume I/O & Subvolume Cropping (Poin 2)
# ---------------------------------------------------------------------------

def open_raw_memmap(
    raw_path: str | Path,
    dims: tuple[int, int, int] = (1000, 1000, 1000),
    dtype: str = "uint8",
) -> np.memmap:
    """Opens a 3D .raw volume via memmap in (z, y, x) C-order."""
    nz, ny, nx = dims[2], dims[1], dims[0]
    return np.memmap(str(raw_path), dtype=np.dtype(dtype), mode="r", shape=(nz, ny, nx))


def crop_subvolume(
    raw_path: str | Path,
    x0: int,
    y0: int,
    z0: int,
    size: int = 100,
    dims: tuple[int, int, int] = (1000, 1000, 1000),
    dtype: str = "uint8",
) -> np.ndarray:
    """Crops a cubic subvolume [z0:z0+size, y0:y0+size, x0:x0+size] as a RAM copy."""
    mm = open_raw_memmap(raw_path, dims=dims, dtype=dtype)
    return np.array(mm[z0 : z0 + size, y0 : y0 + size, x0 : x0 + size], copy=True)


def compute_otsu_threshold(gray: np.ndarray) -> int:
    """Computes global Otsu threshold on an 8-bit grayscale array."""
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


def to_pore_mask(binary_vol: np.ndarray, pore_is_zero: bool = True) -> np.ndarray:
    """Converts raw binary volume into boolean mask where True = Pore, False = Solid."""
    if pore_is_zero:
        return binary_vol == 0
    return binary_vol > 0


# ---------------------------------------------------------------------------
# 2. Exporters: Fortran Data.txt, Palabos .dat, ParaView .vti & .vtk
# ---------------------------------------------------------------------------

def write_fortran_data_txt(pore_mask: np.ndarray, out_path: str | Path) -> Path:
    """
    Writes 1-based phase labels for amodel.f and elas3d_mpi.f:
      Phase 1 = Solid (Quartz matrix)
      Phase 2 = Pore (Fluid/Brine)
    Input pore_mask has shape (nz, ny, nx); C-order flatten iterates x fastest,
    then y, then z, matching Fortran `do k=1,nz; do j=1,ny; do i=1,nx`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.where(pore_mask, 2, 1).astype(np.uint8).ravel(order="C")
    np.savetxt(str(out_path), labels, fmt="%d")
    return out_path


def write_palabos_dat(pore_mask: np.ndarray, out_path: str | Path) -> Path:
    """
    Writes Palabos 3D permeability geometry file:
      0 = Pore (Fluid)
      1 = Solid (Bounce-back wall)
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Palabos permeability tutorial reads (x, y, z) with z fastest or C-order;
    # transpose (z, y, x) -> (x, y, z) then C-order matches Data1.txt conversion.
    pal = np.where(pore_mask, 0, 1).astype(np.uint8).ravel(order="C")
    np.savetxt(str(out_path), pal, fmt="%d")
    return out_path


def write_vti(
    volume: np.ndarray,
    out_path: str | Path,
    voxel_um: float = 2.25,
    array_name: str = "phase",
) -> Path:
    """
    Writes a ParaView-native VTK XML ImageData (.vti) file with physical spacing.
    Input volume shape is (nz, ny, nx). No external VTK library required.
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


def write_pnm_vtk(
    pore_coords_um: np.ndarray,
    pore_radii_um: np.ndarray,
    pore_coord_num: np.ndarray,
    throat_conns: np.ndarray,
    throat_radii_um: np.ndarray,
    out_path: str | Path,
) -> Path:
    """
    Writes a ParaView-native Legacy VTK PolyData (.vtk) file for the Pore Network Model.
    In ParaView:
      - Apply Glyph (Sphere) scaled by `pore_radius_um` to render pore bodies.
      - Apply Tube scaled by `throat_radius_um` to render pore throats.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pores = len(pore_coords_um)
    n_throats = len(throat_conns)

    lines = [
        "# vtk DataFile Version 3.0",
        "Pore Network Model (DRP Geotom Studio)",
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
# 3. Material Analysis: Porosity, PSD, GSD (Poin 3)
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
    for separating individual pores or grains without heavy external dependencies.
    Returns (labels, edt_distance).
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

    # Assign each foreground voxel to its nearest peak via EDT on inverted markers
    _, nearest_idx = ndimage.distance_transform_edt(markers == 0, return_indices=True)
    labels = markers[tuple(nearest_idx)] * mask.astype(np.int32)
    return labels.astype(np.int32), dist


def analyze_material(pore_mask: np.ndarray, voxel_um: float = 2.25) -> dict[str, Any]:
    """
    Computes Poin 3 metrics:
      - Total porosity, percolating (effective) porosity along X/Y/Z, isolated porosity
      - Pore Size Distribution (PSD): equivalent diameters in um
      - Grain Size Distribution (GSD): equivalent diameters in um
    """
    total_voxels = pore_mask.size
    pore_voxels = int(pore_mask.sum())
    porosity_total = pore_voxels / total_voxels

    perc_x = _connected_percolating_mask(pore_mask, axis=2)
    perc_y = _connected_percolating_mask(pore_mask, axis=1)
    perc_z = _connected_percolating_mask(pore_mask, axis=0)
    perc_any = perc_x | perc_y | perc_z
    porosity_eff = float(perc_any.sum()) / total_voxels
    porosity_iso = max(0.0, porosity_total - porosity_eff)

    # Pore Size Distribution (PSD)
    pore_labels, pore_edt = _watershed_regions(pore_mask, min_peak_dist=2)
    pore_counts = np.bincount(pore_labels.ravel())[1:]
    pore_counts = pore_counts[pore_counts > 0]
    pore_vols_um3 = pore_counts * (voxel_um ** 3)
    pore_diams_um = (6.0 * pore_vols_um3 / np.pi) ** (1.0 / 3.0) if len(pore_counts) else np.array([])

    # Grain Size Distribution (GSD)
    solid_mask = ~pore_mask
    grain_labels, grain_edt = _watershed_regions(solid_mask, min_peak_dist=3)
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
# 4. Pore Network Model (PNM) Extraction (Poin 5)
# ---------------------------------------------------------------------------

def extract_pnm(
    pore_mask: np.ndarray,
    voxel_um: float = 2.25,
    pore_labels: np.ndarray | None = None,
    pore_edt: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Extracts a 3D Pore Network Model (pore bodies + throats + coordination number + tortuosity).
    """
    if pore_labels is None or pore_edt is None:
        pore_labels, pore_edt = _watershed_regions(pore_mask, min_peak_dist=2)

    unique_ids = np.unique(pore_labels)
    unique_ids = unique_ids[unique_ids > 0]
    n_pores = len(unique_ids)
    if n_pores == 0:
        return {
            "n_pores": 0,
            "n_throats": 0,
            "mean_coord_num": 0.0,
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

    # Remap labels to contiguous 1..n_pores
    id_map = np.zeros(int(unique_ids.max()) + 1, dtype=np.int32)
    id_map[unique_ids] = np.arange(1, n_pores + 1, dtype=np.int32)
    labels = id_map[pore_labels]

    # Pore centroids (z, y, x) -> convert to (x, y, z) in um
    centroids_zyx = np.array(ndimage.center_of_mass(labels > 0, labels, index=np.arange(1, n_pores + 1)))
    pore_coords_um = centroids_zyx[:, ::-1] * voxel_um

    # Equivalent sphere radius from volume
    counts = np.bincount(labels.ravel())[1:]
    pore_radii_um = ((3.0 * counts / (4.0 * np.pi)) ** (1.0 / 3.0)) * voxel_um

    # Detect throats: adjacent voxels with different non-zero pore labels along X, Y, Z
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

    throat_conns = np.array(list(throat_dict.keys()), dtype=np.int32) if throat_dict else np.zeros((0, 2), dtype=np.int32)
    throat_radii_um = np.array(list(throat_dict.values()), dtype=np.float64) if throat_dict else np.zeros(0)

    coord_num = np.zeros(n_pores, dtype=np.int32)
    if len(throat_conns) > 0:
        np.add.at(coord_num, throat_conns[:, 0], 1)
        np.add.at(coord_num, throat_conns[:, 1], 1)
        vecs = pore_coords_um[throat_conns[:, 1]] - pore_coords_um[throat_conns[:, 0]]
        throat_lengths = np.linalg.norm(vecs, axis=1)
        mean_throat_len = float(np.mean(throat_lengths))
        # Geometric tortuosity proxy: ratio of total throat length to net X-span projection
        dx_abs = np.abs(vecs[:, 0])
        valid = dx_abs > 1e-6
        tortuosity_est = float(np.median(throat_lengths[valid] / dx_abs[valid])) if np.any(valid) else 1.0
    else:
        mean_throat_len = 0.0
        tortuosity_est = 0.0

    return {
        "n_pores": int(n_pores),
        "n_throats": int(len(throat_conns)),
        "mean_coord_num": round(float(np.mean(coord_num)), 3),
        "max_coord_num": int(np.max(coord_num)) if n_pores else 0,
        "mean_pore_radius_um": round(float(np.mean(pore_radii_um)), 3),
        "mean_throat_radius_um": round(float(np.mean(throat_radii_um)), 3) if len(throat_radii_um) else 0.0,
        "mean_throat_length_um": round(mean_throat_len, 3),
        "tortuosity_est": round(tortuosity_est, 3),
        "pore_coords_um": pore_coords_um,
        "pore_radii_um": pore_radii_um,
        "pore_coord_num": coord_num,
        "throat_conns": throat_conns,
        "throat_radii_um": throat_radii_um,
    }


# ---------------------------------------------------------------------------
# 5. Auto-Patcher for amodel.f & elas3d_mpi.f (Poin 4)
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
    ex: float = 1.0,
    ey: float = 1.0,
    ez: float = 1.0,
    kmax: int = 40,
    ldemb: int = 50,
) -> tuple[Path, list[str]]:
    """
    Automatically edits amodel.f at the exact Fortran configuration lines
    and returns (output_path, list_of_change_summaries).
    """
    src = Path(template_path).read_text(encoding="latin1")
    ns = nx * ny * nz
    changes: list[str] = []

    # 1. Replace static array dimension (1000000 -> ns)
    old_dim_match = re.search(r"real\s+u\((\d+)\)", src, re.IGNORECASE)
    if old_dim_match:
        old_ns = old_dim_match.group(1)
        if old_ns != str(ns):
            src = src.replace(f"({old_ns}", f"({ns}")
            changes.append(f"Array size: ({old_ns}) -> ({ns})")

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
            line = f"      nx={nx}"
        elif re.match(r"^\s*ny\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ny={ny}"
        elif re.match(r"^\s*nz\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nz={nz}"
        elif re.match(r"^\s*nphase\s*=\s*\d+", line, re.IGNORECASE):
            line = "      nphase=2"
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
        elif re.match(r"^\s*ex\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ex={ex:.6g}"
        elif re.match(r"^\s*ey\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ey={ey:.6g}"
        elif re.match(r"^\s*ez\s*=\s*[0-9.eEdD+-]+", line, re.IGNORECASE):
            line = f"          ez={ez:.6g}"
        elif re.match(r"^\s*kmax\s*=\s*\d+", line, re.IGNORECASE):
            line = f"        kmax={kmax}"
        elif re.match(r"^\s*ldemb\s*=\s*\d+", line, re.IGNORECASE):
            line = f"        ldemb={ldemb}"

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
    kmax: int = 20,
    ldemb: int = 50,
) -> tuple[Path, list[str]]:
    """
    Automatically edits elas3d_mpi.f at the exact Fortran configuration lines
    (grid size, nphase=2, input/output filenames, kmax/ldemb, phasemod_init)
    and returns (output_path, list_of_change_summaries).
    """
    lines = Path(template_path).read_text(encoding="latin1").splitlines()
    changes: list[str] = []
    new_lines: list[str] = []
    in_phasemod = False

    for idx, line in enumerate(lines, start=1):
        orig = line
        low = line.lower().strip()
        if low.startswith("subroutine phasemod_init"):
            in_phasemod = True
        elif in_phasemod and low == "return":
            in_phasemod = False

        if re.match(r"^\s*nx\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nx={nx}"
        elif re.match(r"^\s*ny\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ny={ny}"
        elif re.match(r"^\s*nz\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      nz={nz}"
        elif re.match(r"^\s*nphase\s*=\s*\d+", line, re.IGNORECASE):
            line = "      nphase=2"
        elif re.match(r"^\s*open\s*\(\s*unit\s*=\s*9", line, re.IGNORECASE):
            line = f"            open (unit=9,file='{input_file}')"
        elif re.match(r"^\s*open\s*\(\s*unit\s*=\s*7", line, re.IGNORECASE):
            line = f"            open (unit=7,file='{output_file}')"
        elif re.match(r"^\s*kmax\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      kmax={kmax}"
        elif re.match(r"^\s*ldemb\s*=\s*\d+", line, re.IGNORECASE):
            line = f"      ldemb={ldemb}"
        elif in_phasemod and re.match(r"^\s*phasemod\(1,1\)\s*=", line, re.IGNORECASE):
            line = f"      phasemod(1,1)={k_solid_gpa:.4f}d0"
        elif in_phasemod and re.match(r"^\s*phasemod\(1,2\)\s*=", line, re.IGNORECASE):
            line = f"      phasemod(1,2)={g_solid_gpa:.4f}d0"
        elif in_phasemod and re.match(r"^\s*phasemod\(2,1\)\s*=", line, re.IGNORECASE):
            line = f"      phasemod(2,1)={k_pore_gpa:.4f}d0"
        elif in_phasemod and re.match(r"^\s*phasemod\(2,2\)\s*=", line, re.IGNORECASE):
            line = f"      phasemod(2,2)={g_pore_gpa:.4f}d0"

        if line != orig:
            changes.append(f"Line {idx}: `{orig.strip()}` -> `{line.strip()}`")
        new_lines.append(line)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(new_lines) + "\n", encoding="latin1")
    return out_path, changes


# ---------------------------------------------------------------------------
# 6. Output Parsers & Simulation Runners (Poin 4)
# ---------------------------------------------------------------------------

def parse_amodel_output(out_path: str | Path, sigma_pore: float = 1.0, porosity: float | None = None) -> dict[str, Any]:
    """Parses a.output.dat to extract Jx, Jy, Jz, sigma_eff, rho_eff, Formation Factor F, and m."""
    text = Path(out_path).read_text(encoding="latin1", errors="replace")
    nums = re.findall(
        r"currx\s*=\s*([0-9.eEdD+-]+).*?curry\s*=\s*([0-9.eEdD+-]+).*?currz\s*=\s*([0-9.eEdD+-]+)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not nums:
        # Fallback: look for 3 floats after 'Average currents' or last line with 3 scientific floats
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
        m_exp = round(-np.log(ff) / np.log(porosity), 3)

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
) -> dict[str, Any]:
    """Parses elas3d_mpi output file for K, G, E, nu, and computes Vp, Vs (m/s)."""
    text = Path(out_path).read_text(encoding="latin1", errors="replace")

    def _find(pattern: str) -> float | None:
        m = re.findall(pattern, text, flags=re.IGNORECASE)
        return float(m[-1].replace("D", "E").replace("d", "e")) if m else None

    k_gpa = _find(r"bulk\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    g_gpa = _find(r"shear\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    e_gpa = _find(r"youngs?\s+modulus\s*=\s*([0-9.eEdD+-]+)")
    nu = _find(r"poissons?\s+ratio\s*=\s*([0-9.eEdD+-]+)")

    res: dict[str, Any] = {
        "K_GPa": round(k_gpa, 4) if k_gpa is not None else None,
        "G_GPa": round(g_gpa, 4) if g_gpa is not None else None,
        "E_GPa": round(e_gpa, 4) if e_gpa is not None else None,
        "nu": round(nu, 4) if nu is not None else None,
    }
    if k_gpa is not None and g_gpa is not None and porosity is not None:
        rho_eff = (1.0 - porosity) * rho_solid_kgm3 + porosity * rho_fluid_kgm3
        vp = np.sqrt(((k_gpa + 4.0 / 3.0 * g_gpa) * 1e9) / rho_eff)
        vs = np.sqrt((g_gpa * 1e9) / rho_eff)
        res["rho_bulk_kgm3"] = round(rho_eff, 1)
        res["Vp_m_s"] = round(float(vp), 1)
        res["Vs_m_s"] = round(float(vs), 1)
    return res


def parse_palabos_log(log_text: str, voxel_um: float = 2.25) -> dict[str, Any]:
    """Parses Palabos permeability stdout and converts k_LB (lu^2) to Darcy & mD."""
    m = re.findall(r"Permeability\s*=\s*([0-9.eEdD+-]+)", log_text, flags=re.IGNORECASE)
    if not m:
        return {"k_LB_lu2": None, "k_mD": None}
    k_lb = float(m[-1])
    # k_phys (m^2) = k_LB * (dx_m)^2; 1 Darcy = 9.869233e-13 m^2 -> 1 mD = 9.869233e-16 m^2
    dx_m = voxel_um * 1e-6
    k_m2 = k_lb * (dx_m ** 2)
    k_md = k_m2 / 9.869233e-16
    return {
        "k_LB_lu2": round(k_lb, 6),
        "k_mD": round(k_md, 3),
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

"""
Geotom DRP Localhost Studio — Streamlit Web App for UAS Geotomografi
Run on WSL2: streamlit run app.py --server.port 8501
Open in Windows browser: http://localhost:8501
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import drp_engine as eng

st.set_page_config(
    page_title="Geotom DRP Localhost Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Geotom DRP Localhost Studio")
st.caption("Pipeline UAS Geotomografi (Poin 2–5): Crop 3+ Sub-Sampel, Material Analysis, Auto-Edit Fortran & Palabos Runner, PNM, dan ParaView Exporter")


# ---------------------------------------------------------------------------
# Sidebar — Global Paths & Sub-Sample Manager
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Konfigurasi Path (WSL2)")
    data_dir = Path(st.text_input("Folder Data Kirby (.raw)", value="/mnt/d/Geotom/UAS_Kirby"))
    gray_file = data_dir / st.text_input("File Grayscale Filtered", value="Kirby_2d25um_grayscale_filtered.raw")
    bin_file = data_dir / st.text_input("File Binary", value="Kirby_2d25um_binary.raw")
    work_root = Path(st.text_input("Folder Output Kerja", value="/mnt/d/Geotom/UAS_Kirby/workspace"))

    st.divider()
    st.subheader("Parameter Volume Asli")
    c1, c2 = st.columns(2)
    vol_dim = c1.number_input("Dimensi Asli (N)", min_value=100, max_value=2000, value=1000, step=100)
    voxel_um = c2.number_input("Voxel (µm)", min_value=0.1, max_value=50.0, value=2.25, step=0.05)
    pore_is_zero = st.checkbox("Di file binary: nilai 0 = Pori", value=True, help="Jika hasil porositas jadi ~80%, matikan centang ini.")

    st.divider()
    st.subheader("Path Solver Lokal (WSL2)")
    amodel_tpl = Path(st.text_input("Template amodel.f", value="/mnt/d/Geotom/electricity/amodel.f"))
    elas_tpl = Path(st.text_input("Template elas3d_mpi.f", value="/mnt/d/Geotom/elasticity/elas3d_mpi.f"))
    palabos_bin = Path(
        st.text_input(
            "Binary Palabos permeability",
            value=str(Path.home() / "palabos/examples/tutorial/permeability/permeability"),
        )
    )
    n_cores = st.slider("Jumlah Core MPI (mpirun -np)", min_value=1, max_value=8, value=4)

    st.divider()
    st.subheader("Sub-Sampel Aktif")
    work_root.mkdir(parents=True, exist_ok=True)
    existing_subs = sorted([p.name for p in work_root.iterdir() if p.is_dir() and (p / "pore_mask.npy").exists()])
    sub_name = st.text_input("Nama Sub-Sampel Aktif", value=existing_subs[0] if existing_subs else "Sub1")
    if existing_subs:
        picked = st.selectbox("Atau pilih sub-sampel tersimpan:", options=existing_subs)
        if st.button("Gunakan Sub-Sampel Terpilih", use_container_width=True):
            sub_name = picked
            st.session_state["active_sub"] = picked
    if "active_sub" in st.session_state and st.session_state["active_sub"] in existing_subs:
        sub_name = st.session_state["active_sub"]


def get_sub_dir(name: str) -> Path:
    d = work_root / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_summary(name: str) -> dict:
    p = get_sub_dir(name) / "summary.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"sub_name": name}


def save_summary(name: str, updates: dict) -> dict:
    s = load_summary(name)
    s.update(updates)
    (get_sub_dir(name) / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Crop & Image Processing (Poin 2)",
    "2. Material Analysis (Poin 3)",
    "3. Physics Sim & Auto-Edit (Poin 4)",
    "4. Pore Network Model (Poin 5)",
    "5. Rekap 3 Sub-Sampel & ParaView",
])


# ===========================================================================
# TAB 1: Crop & Image Processing (Poin 2)
# ===========================================================================
with tab1:
    st.subheader("Crop Subvolume dari 1000³ & Validasi Segmentasi")

    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    if col_p1.button("Preset Sub1 (100, 100, 450)", use_container_width=True):
        st.session_state.update({"cx": 100, "cy": 100, "cz": 450, "csub": "Sub1"})
    if col_p2.button("Preset Sub2 (450, 450, 450)", use_container_width=True):
        st.session_state.update({"cx": 450, "cy": 450, "cz": 450, "csub": "Sub2"})
    if col_p3.button("Preset Sub3 (750, 200, 450)", use_container_width=True):
        st.session_state.update({"cx": 750, "cy": 200, "cz": 450, "csub": "Sub3"})
    crop_size = col_p4.selectbox("Ukuran Subvolume (N³)", options=[64, 100, 128, 150, 200], index=1)

    max_coord = int(vol_dim - crop_size)
    c_name, c_x, c_y, c_z = st.columns(4)
    target_sub = c_name.text_input("Simpan sebagai", value=st.session_state.get("csub", sub_name))
    x0 = c_x.slider("Koordinat X0", 0, max_coord, min(st.session_state.get("cx", 100), max_coord), step=10)
    y0 = c_y.slider("Koordinat Y0", 0, max_coord, min(st.session_state.get("cy", 100), max_coord), step=10)
    z0 = c_z.slider("Koordinat Z0", 0, max_coord, min(st.session_state.get("cz", 450), max_coord), step=10)

    if not bin_file.exists():
        st.warning(f"File binary tidak ditemukan di `{bin_file}`. Pastikan path di sidebar benar.")
    else:
        slice_idx = st.slider("Preview Slice Z (lokal)", 0, crop_size - 1, crop_size // 2)
        dims = (int(vol_dim), int(vol_dim), int(vol_dim))

        bin_sub = eng.crop_subvolume(bin_file, x0, y0, z0, size=crop_size, dims=dims)
        pore_mask = eng.to_pore_mask(bin_sub, pore_is_zero=pore_is_zero)
        phi_bin = float(pore_mask.mean()) * 100.0

        has_gray = gray_file.exists()
        if has_gray:
            gray_sub = eng.crop_subvolume(gray_file, x0, y0, z0, size=crop_size, dims=dims)
            otsu_t = eng.compute_otsu_threshold(gray_sub)
            otsu_mask = gray_sub < otsu_t
            phi_otsu = float(otsu_mask.mean()) * 100.0
        else:
            gray_sub, otsu_t, otsu_mask, phi_otsu = None, None, None, None

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Ukuran Fisik Kubus", f"{crop_size * voxel_um:.1f} µm")
        m2.metric("Porositas (Binary Portal)", f"{phi_bin:.2f} %")
        if has_gray:
            m3.metric("Threshold Otsu (Grayscale)", f"{otsu_t}")
            m4.metric("Porositas (Otsu Mandiri)", f"{phi_otsu:.2f} %")

        fig, axes = plt.subplots(1, 3 if has_gray else 1, figsize=(12, 4))
        if has_gray:
            axes[0].imshow(gray_sub[slice_idx], cmap="gray")
            axes[0].set_title(f"Grayscale Filtered (z={z0+slice_idx})")
            axes[1].imshow(otsu_mask[slice_idx], cmap="binary_r")
            axes[1].set_title(f"Segmentasi Otsu (T={otsu_t}, φ={phi_otsu:.1f}%)")
            axes[2].imshow(pore_mask[slice_idx], cmap="binary_r")
            axes[2].set_title(f"Binary Portal (φ={phi_bin:.1f}%)")
            for ax in axes:
                ax.axis("off")
        else:
            axes.imshow(pore_mask[slice_idx], cmap="binary_r")
            axes.set_title(f"Binary Portal (φ={phi_bin:.1f}%)")
            axes.axis("off")
        st.pyplot(fig)
        plt.close(fig)

        if st.button(f"Simpan & Ekspor Semua Format untuk `{target_sub}`", type="primary", use_container_width=True):
            sdir = get_sub_dir(target_sub)
            pv_dir = sdir / "paraview"
            pv_dir.mkdir(exist_ok=True)
            with st.spinner("Menyimpan .npy, Data.txt (Fortran), Palabos .dat, dan ParaView .vti..."):
                np.save(sdir / "pore_mask.npy", pore_mask)
                eng.write_fortran_data_txt(pore_mask, sdir / f"Data_{target_sub}.txt")
                eng.write_palabos_dat(pore_mask, sdir / f"{target_sub}_palabos.dat")
                eng.write_vti(pore_mask.astype(np.uint8), pv_dir / f"{target_sub}_pore_mask.vti", voxel_um=voxel_um, array_name="pore_mask")
                if has_gray and gray_sub is not None:
                    np.save(sdir / "gray_sub.npy", gray_sub)
                    eng.write_vti(gray_sub, pv_dir / f"{target_sub}_grayscale.vti", voxel_um=voxel_um, array_name="grayscale")

                # Simpan gambar Poin 2 untuk slide
                fig2, ax2 = plt.subplots(1, 3 if has_gray else 1, figsize=(12, 4), dpi=180)
                if has_gray:
                    ax2[0].imshow(gray_sub[slice_idx], cmap="gray"); ax2[0].set_title("Grayscale Filtered"); ax2[0].axis("off")
                    ax2[1].imshow(otsu_mask[slice_idx], cmap="binary_r"); ax2[1].set_title(f"Otsu (T={otsu_t}, φ={phi_otsu:.2f}%)"); ax2[1].axis("off")
                    ax2[2].imshow(pore_mask[slice_idx], cmap="binary_r"); ax2[2].set_title(f"Binary Portal (φ={phi_bin:.2f}%)"); ax2[2].axis("off")
                else:
                    ax2.imshow(pore_mask[slice_idx], cmap="binary_r"); ax2.set_title(f"Binary (φ={phi_bin:.2f}%)"); ax2.axis("off")
                fig2.tight_layout()
                fig2.savefig(sdir / f"{target_sub}_poin2_segmentation.png", dpi=180)
                plt.close(fig2)

                save_summary(target_sub, {
                    "sub_name": target_sub,
                    "x0": x0, "y0": y0, "z0": z0, "size": crop_size,
                    "voxel_um": voxel_um,
                    "porosity_binary_pct": round(phi_bin, 3),
                    "otsu_threshold": otsu_t,
                    "porosity_otsu_pct": round(phi_otsu, 3) if phi_otsu is not None else None,
                })
                st.session_state["active_sub"] = target_sub
            st.success(f"Berhasil! Semua file `{target_sub}` tersimpan di `{sdir}` (termasuk `.vti` di folder `paraview/`).")


# ===========================================================================
# TAB 2: Material Analysis (Poin 3)
# ===========================================================================
with tab2:
    st.subheader(f"Analisis Sifat Material Batuan — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    mask_path = sdir / "pore_mask.npy"

    if not mask_path.exists():
        st.info(f"Sub-sampel `{sub_name}` belum di-crop. Silakan jalankan Tab 1 terlebih dahulu.")
    else:
        if st.button(f"Jalankan Analisis Porositas, PSD & GSD ({sub_name})", type="primary"):
            pore_mask = np.load(mask_path)
            with st.spinner("Menghitung porositas total/efektif, 3D Distance Transform, PSD, dan GSD..."):
                mat = eng.analyze_material(pore_mask, voxel_um=voxel_um)
                np.save(sdir / "pore_labels.npy", mat["pore_labels"])
                np.save(sdir / "pore_edt.npy", mat["pore_edt"])
                eng.write_vti(mat["pore_edt"] * voxel_um, sdir / "paraview" / f"{sub_name}_pore_radius_map.vti", voxel_um=voxel_um, array_name="pore_radius_um")

                # Plot PSD & GSD
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=180)
                if len(mat["pore_diams_um"]):
                    ax1.hist(mat["pore_diams_um"], bins=30, color="#0f766e", edgecolor="white")
                ax1.set_title(f"Pore Size Distribution ({sub_name})\nMean={mat['psd_mean_um']} µm, Median={mat['psd_median_um']} µm")
                ax1.set_xlabel("Equivalent Pore Diameter (µm)")
                ax1.set_ylabel("Count")

                if len(mat["grain_diams_um"]):
                    ax2.hist(mat["grain_diams_um"], bins=30, color="#0f3d5e", edgecolor="white")
                ax2.set_title(f"Grain Size Distribution ({sub_name})\nMean={mat['gsd_mean_um']} µm, Median={mat['gsd_median_um']} µm")
                ax2.set_xlabel("Equivalent Grain Diameter (µm)")
                ax2.set_ylabel("Count")
                fig.tight_layout()
                fig.savefig(sdir / f"{sub_name}_poin3_psd_gsd.png", dpi=180)
                plt.close(fig)

                # Save CSV distributions
                pd.DataFrame({"pore_diameter_um": mat["pore_diams_um"]}).to_csv(sdir / f"{sub_name}_psd.csv", index=False)
                pd.DataFrame({"grain_diameter_um": mat["grain_diams_um"]}).to_csv(sdir / f"{sub_name}_gsd.csv", index=False)

                scalar_keys = [
                    "porosity_total_pct", "porosity_eff_pct", "porosity_iso_pct",
                    "porosity_perc_x_pct", "porosity_perc_y_pct", "porosity_perc_z_pct",
                    "n_pores", "psd_mean_um", "psd_median_um", "psd_max_um",
                    "n_grains", "gsd_mean_um", "gsd_median_um", "gsd_max_um",
                ]
                save_summary(sub_name, {k: mat[k] for k in scalar_keys})
            st.success("Analisis Poin 3 selesai dan grafik tersimpan!")

        summ = load_summary(sub_name)
        if "porosity_total_pct" in summ:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Porositas Total", f"{summ['porosity_total_pct']} %")
            c2.metric("Porositas Efektif", f"{summ['porosity_eff_pct']} %")
            c3.metric("Mean Pore Diameter", f"{summ['psd_mean_um']} µm")
            c4.metric("Mean Grain Diameter", f"{summ['gsd_mean_um']} µm")
            img_p = sdir / f"{sub_name}_poin3_psd_gsd.png"
            if img_p.exists():
                st.image(str(img_p), use_container_width=True)


# ===========================================================================
# TAB 3: Physics Simulations & Auto-Edit Fortran (Poin 4)
# ===========================================================================
with tab3:
    st.subheader(f"Simulasi Sifat Fisis & Auto-Edit Kode — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    summ = load_summary(sub_name)
    nx = ny = nz = int(summ.get("size", 100))
    phi_frac = (summ.get("porosity_total_pct") or summ.get("porosity_binary_pct") or 18.0) / 100.0
    data_txt = sdir / f"Data_{sub_name}.txt"
    pal_dat = sdir / f"{sub_name}_palabos.dat"

    if not data_txt.exists():
        st.info(f"File `{data_txt.name}` belum ada. Silakan jalankan Tab 1 dulu.")
    else:
        sim_tab1, sim_tab2, sim_tab3 = st.tabs(["Resistivity (amodel.f)", "Elastisitas (elas3d_mpi.f)", "Permeabilitas (Palabos 3D)"])

        # --- Resistivity ---
        with sim_tab1:
            c1, c2, c3, c4 = st.columns(4)
            sig_solid = c1.number_input("σ Matriks Kuarsa (Phase 1, S/m)", value=0.0, format="%.6f")
            sig_pore = c2.number_input("σ Brine Pori (Phase 2, S/m)", value=1.0, format="%.4f")
            e_kmax = c3.number_input("kmax (amodel)", min_value=5, max_value=200, value=40)
            e_ldemb = c4.number_input("ldemb (amodel)", min_value=10, max_value=200, value=50)

            ec1, ec2, ec3 = st.columns(3)
            ex = ec1.number_input("Ex", value=1.0)
            ey = ec2.number_input("Ey", value=1.0)
            ez = ec3.number_input("Ez", value=1.0)

            run_dir = sdir / "electricity"
            if st.button("Auto-Edit amodel.f, Compile & Run", type="primary"):
                if not amodel_tpl.exists():
                    st.error(f"Template `{amodel_tpl}` tidak ditemukan.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    shutil.copy2(data_txt, run_dir / data_txt.name)
                    patched_f, changes = eng.patch_amodel_fortran(
                        amodel_tpl, run_dir / "amodel.f",
                        nx=nx, ny=ny, nz=nz,
                        input_file=data_txt.name, output_file="a.output.dat",
                        sigma_solid=sig_solid, sigma_pore=sig_pore,
                        ex=ex, ey=ey, ez=ez, kmax=int(e_kmax), ldemb=int(e_ldemb),
                    )
                    with st.expander("Baris amodel.f yang otomatis diubah"):
                        st.markdown("\n".join(f"- {c}" for c in changes))
                    with st.spinner("Compile gfortran & menjalankan amodel.exe..."):
                        rc1, out1 = eng.run_cmd(["gfortran", "-O2", "amodel.f", "-o", "amodel.exe"], run_dir)
                        if rc1 != 0:
                            st.error("Compile gagal:")
                            st.code(out1)
                        else:
                            rc2, out2 = eng.run_cmd(["./amodel.exe"], run_dir)
                            st.code(out2[-2000:] if out2 else "Selesai (lihat a.output.dat)")
                            parsed = eng.parse_amodel_output(run_dir / "a.output.dat", sigma_pore=sig_pore, porosity=phi_frac)
                            save_summary(sub_name, parsed)
                            st.success("Simulasi Resistivity selesai!")
                            st.json(parsed)

        # --- Elasticity ---
        with sim_tab2:
            c1, c2, c3, c4 = st.columns(4)
            k_solid = c1.number_input("K Kuarsa (Phase 1, GPa)", value=37.0)
            g_solid = c2.number_input("G Kuarsa (Phase 1, GPa)", value=44.0)
            k_pore = c3.number_input("K Air Pori (Phase 2, GPa)", value=2.2)
            g_pore = c4.number_input("G Air Pori (Phase 2, GPa)", value=0.0)

            ec1, ec2 = st.columns(2)
            el_kmax = ec1.number_input("kmax (elas3d)", min_value=5, max_value=100, value=20)
            el_ldemb = ec2.number_input("ldemb (elas3d)", min_value=10, max_value=200, value=50)

            run_dir = sdir / "elasticity"
            if st.button("Auto-Edit elas3d_mpi.f, Compile MPI & Run", type="primary"):
                if not elas_tpl.exists():
                    st.error(f"Template `{elas_tpl}` tidak ditemukan.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    shutil.copy2(data_txt, run_dir / data_txt.name)
                    patched_f, changes = eng.patch_elas3d_fortran(
                        elas_tpl, run_dir / "elas3d_mpi.f",
                        nx=nx, ny=ny, nz=nz,
                        input_file=data_txt.name, output_file="elas_output.out",
                        k_solid_gpa=k_solid, g_solid_gpa=g_solid,
                        k_pore_gpa=k_pore, g_pore_gpa=g_pore,
                        kmax=int(el_kmax), ldemb=int(el_ldemb),
                    )
                    with st.expander("Baris elas3d_mpi.f yang otomatis diubah"):
                        st.markdown("\n".join(f"- {c}" for c in changes))
                    with st.spinner(f"Compile mpifort & menjalankan mpirun -np {n_cores} ./elas3d.exe ..."):
                        rc1, out1 = eng.run_cmd(
                            ["mpifort", "-O2", "-fallow-argument-mismatch", "elas3d_mpi.f", "-o", "elas3d.exe"],
                            run_dir,
                        )
                        if rc1 != 0:
                            st.error("Compile MPI gagal:")
                            st.code(out1)
                        else:
                            rc2, out2 = eng.run_cmd(
                                ["mpirun", "--oversubscribe", "-np", str(n_cores), "./elas3d.exe"],
                                run_dir,
                            )
                            st.code(out2[-2500:] if out2 else "Selesai")
                            if (run_dir / "elas_output.out").exists():
                                parsed = eng.parse_elas3d_output(run_dir / "elas_output.out", porosity=phi_frac)
                                save_summary(sub_name, parsed)
                                st.success("Simulasi Elastisitas selesai!")
                                st.json(parsed)

        # --- Permeability ---
        with sim_tab3:
            delta_p = st.number_input("Delta P (Palabos)", value=0.00005, format="%.6f")
            run_dir = sdir / "permeability"
            if st.button("Jalankan Palabos 3D Permeability & Salin .vti ke ParaView", type="primary"):
                if not palabos_bin.exists():
                    st.error(f"Binary Palabos tidak ditemukan di `{palabos_bin}`.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    tmp_dir = run_dir / "tmp"
                    tmp_dir.mkdir(exist_ok=True)
                    shutil.copy2(pal_dat, run_dir / pal_dat.name)
                    cmd = [
                        "mpirun", "--oversubscribe", "-np", str(n_cores),
                        str(palabos_bin), pal_dat.name, "tmp/",
                        str(nx), str(ny), str(nz), f"{delta_p:.8f}",
                    ]
                    with st.spinner("Menjalankan Palabos 3D (butuh beberapa menit tergantung iterasi)..."):
                        rc, out = eng.run_cmd(cmd, run_dir)
                    (run_dir / "palabos_log.txt").write_text(out, encoding="utf-8")
                    st.code(out[-2500:])
                    parsed = eng.parse_palabos_log(out, voxel_um=voxel_um)
                    save_summary(sub_name, parsed)

                    # Salin semua .vti hasil Palabos ke folder paraview/
                    pv_dir = sdir / "paraview"
                    pv_dir.mkdir(exist_ok=True)
                    copied = []
                    for vti in tmp_dir.glob("*.vti"):
                        dst = pv_dir / f"{sub_name}_{vti.name}"
                        shutil.copy2(vti, dst)
                        copied.append(dst.name)
                    st.success(f"Permeabilitas selesai! k = {parsed.get('k_mD')} mD. File ParaView disalin: {copied}")


# ===========================================================================
# TAB 4: Pore Network Model (Poin 5)
# ===========================================================================
with tab4:
    st.subheader(f"Modelling Pore Structure (PNM) — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    mask_path = sdir / "pore_mask.npy"

    if not mask_path.exists():
        st.info(f"Sub-sampel `{sub_name}` belum di-crop. Silakan jalankan Tab 1 dulu.")
    else:
        if st.button(f"Ekstrak Pore Network Model & Export .vtk ParaView ({sub_name})", type="primary"):
            pore_mask = np.load(mask_path)
            pl = np.load(sdir / "pore_labels.npy") if (sdir / "pore_labels.npy").exists() else None
            pe = np.load(sdir / "pore_edt.npy") if (sdir / "pore_edt.npy").exists() else None
            with st.spinner("Mengekstrak pore bodies, throats, coordination number, dan menulis .vtk..."):
                pnm = eng.extract_pnm(pore_mask, voxel_um=voxel_um, pore_labels=pl, pore_edt=pe)
                pv_dir = sdir / "paraview"
                pv_dir.mkdir(exist_ok=True)
                vtk_path = eng.write_pnm_vtk(
                    pnm["pore_coords_um"], pnm["pore_radii_um"], pnm["pore_coord_num"],
                    pnm["throat_conns"], pnm["throat_radii_um"],
                    pv_dir / f"{sub_name}_pnm_network.vtk",
                )
                # Plot coordination number & throat radius
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=180)
                if len(pnm["pore_coord_num"]):
                    ax1.hist(pnm["pore_coord_num"], bins=range(0, int(pnm["max_coord_num"]) + 2), color="#0f3d5e", edgecolor="white", align="left")
                ax1.set_title(f"Coordination Number ({sub_name})\nMean Z = {pnm['mean_coord_num']}")
                ax1.set_xlabel("Coordination Number (Z)")
                ax1.set_ylabel("Pore Count")

                if len(pnm["throat_radii_um"]):
                    ax2.hist(pnm["throat_radii_um"], bins=25, color="#0f766e", edgecolor="white")
                ax2.set_title(f"Throat Radius Distribution ({sub_name})\nMean r_t = {pnm['mean_throat_radius_um']} µm")
                ax2.set_xlabel("Throat Radius (µm)")
                ax2.set_ylabel("Throat Count")
                fig.tight_layout()
                fig.savefig(sdir / f"{sub_name}_poin5_pnm.png", dpi=180)
                plt.close(fig)

                save_summary(sub_name, {
                    "pnm_n_pores": pnm["n_pores"],
                    "pnm_n_throats": pnm["n_throats"],
                    "pnm_mean_coord_num": pnm["mean_coord_num"],
                    "pnm_mean_pore_radius_um": pnm["mean_pore_radius_um"],
                    "pnm_mean_throat_radius_um": pnm["mean_throat_radius_um"],
                    "pnm_tortuosity_est": pnm["tortuosity_est"],
                })
            st.success(f"PNM selesai! File ParaView tersimpan di `{vtk_path}`.")

        summ = load_summary(sub_name)
        if "pnm_n_pores" in summ:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Pori", summ["pnm_n_pores"])
            c2.metric("Jumlah Throat", summ["pnm_n_throats"])
            c3.metric("Mean Coordination (Z)", summ["pnm_mean_coord_num"])
            c4.metric("Tortuositas (Est.)", summ["pnm_tortuosity_est"])
            img_p = sdir / f"{sub_name}_poin5_pnm.png"
            if img_p.exists():
                st.image(str(img_p), use_container_width=True)
            st.info(
                "**Cara visualisasi PNM di ParaView**: Buka `*_pnm_network.vtk` -> klik **Apply** -> "
                "tambahkan filter **Glyph** (Sphere, Scale Array: `pore_radius_um`) untuk bola pori, dan "
                "tambahkan filter **Tube** (Vary Radius: `By Scalar`, Scalars: `throat_radius_um`) untuk saluran throat!"
            )


# ===========================================================================
# TAB 5: Rekap 3 Sub-Sampel & Standalone ParaView Converter
# ===========================================================================
with tab5:
    st.subheader("Rekap Perbandingan Antar Sub-Sampel")
    rows = []
    for p in sorted(work_root.iterdir()):
        if p.is_dir() and (p / "summary.json").exists():
            rows.append(json.loads((p / "summary.json").read_text(encoding="utf-8")))
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Tabel Rekap (CSV)",
            data=csv_bytes,
            file_name="Rekap_UAS_Geotom_Kirby.csv",
            mime="text/csv",
        )
    else:
        st.info("Belum ada data sub-sampel yang tersimpan.")

    st.divider()
    st.subheader("Converter Mandiri ke Format ParaView (.vti)")
    st.caption("Konversi file `.npy` atau `Data*.txt` (1-kolom Fortran) menjadi `.vti` siap buka di ParaView.")
    conv_src = st.text_input("Path File Sumber (.npy atau .txt)", value=str(get_sub_dir(sub_name) / f"Data_{sub_name}.txt"))
    cc1, cc2, cc3 = st.columns(3)
    conv_n = cc1.number_input("Dimensi Kubus (N)", min_value=10, max_value=500, value=100)
    conv_dx = cc2.number_input("Voxel Spacing (µm)", min_value=0.1, max_value=50.0, value=float(voxel_um))
    conv_out = cc3.text_input("Nama Output .vti", value="converted_rock.vti")

    if st.button("Convert ke ParaView (.vti)"):
        src_p = Path(conv_src)
        if not src_p.exists():
            st.error(f"File tidak ditemukan: `{src_p}`")
        else:
            with st.spinner("Mengonversi ke VTK XML ImageData (.vti)..."):
                if src_p.suffix.lower() == ".npy":
                    vol = np.load(src_p)
                else:
                    flat = np.loadtxt(src_p, dtype=np.uint8)
                    vol = flat.reshape((int(conv_n), int(conv_n), int(conv_n)))
                out_vti = src_p.parent / conv_out
                eng.write_vti(vol, out_vti, voxel_um=float(conv_dx), array_name="rock_phase")
            st.success(f"Berhasil dikonversi! Buka `{out_vti}` langsung di ParaView.")

"""
Geotom DRP Localhost Studio v2.0 (Universal Edition)
End-to-end Digital Rock Physics Streamlit Web Application for WSL2.

Run on WSL2:
  ./start_studio.sh
  # or: streamlit run app.py --server.port 8501
Open in browser:
  http://localhost:8501
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import drp_engine as eng


# ---------------------------------------------------------------------------
# Page Config & Modern Dark + Amber (#facc15) Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Geotom DRP Studio v2.0 — Universal Edition",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
:root {
    --drp-bg: #0b0f19;
    --drp-panel: #131b2e;
    --drp-card: #172036;
    --drp-border: #26324d;
    --drp-amber: #facc15;
    --drp-amber-soft: rgba(250, 204, 21, 0.14);
    --drp-text: #f8fafc;
    --drp-muted: #94a3b8;
    --drp-emerald: #10b981;
}

.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2.5rem !important;
}

/* Primary Buttons: Crisp Amber with High-Contrast Dark Label */
div.stButton > button[kind="primary"],
div.stDownloadButton > button[kind="primary"] {
    background: linear-gradient(135deg, #facc15 0%, #eab308 100%) !important;
    color: #0b0f19 !important;
    font-weight: 700 !important;
    border: 1px solid #fde047 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 14px rgba(250, 204, 21, 0.22) !important;
    transition: all 0.16s ease-in-out !important;
}
div.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #fde047 0%, #facc15 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px rgba(250, 204, 21, 0.34) !important;
}
div.stButton > button[kind="primary"] p {
    color: #0b0f19 !important;
    font-weight: 700 !important;
}

/* Secondary Buttons */
div.stButton > button[kind="secondary"] {
    background-color: #172036 !important;
    color: #f8fafc !important;
    border: 1px solid #2d3b59 !important;
    border-radius: 8px !important;
}
div.stButton > button[kind="secondary"]:hover {
    border-color: #facc15 !important;
    color: #facc15 !important;
}

/* Tabs Styling */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.6rem 1rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #facc15 !important;
}

/* Studio Header Banner */
.drp-hero {
    background: linear-gradient(135deg, #131b2e 0%, #19243d 65%, #232a1c 100%);
    border: 1px solid #2a3756;
    border-left: 5px solid #facc15;
    border-radius: 12px;
    padding: 1.05rem 1.35rem;
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.drp-hero-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 0;
    letter-spacing: -0.01em;
}
.drp-hero-sub {
    font-size: 0.88rem;
    color: #cbd5e1;
    margin: 0.22rem 0 0 0;
}
.drp-badge {
    display: inline-block;
    background: rgba(250, 204, 21, 0.16);
    color: #facc15;
    border: 1px solid rgba(250, 204, 21, 0.45);
    font-size: 0.75rem;
    font-weight: 700;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
}
.drp-badge-cyan {
    background: rgba(56, 189, 248, 0.15);
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.4);
}

/* Telemetry & Metric Cards */
.drp-telemetry-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 0.75rem;
    margin: 0.65rem 0 1.05rem 0;
}
.drp-tcard {
    background: #151e33;
    border: 1px solid #263350;
    border-top: 3px solid #facc15;
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
}
.drp-tcard-label {
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #94a3b8;
    font-weight: 600;
    margin-bottom: 0.25rem;
}
.drp-tcard-val {
    font-size: 1.12rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.25;
}
.drp-tcard-sub {
    font-size: 0.78rem;
    color: #facc15;
    margin-top: 0.25rem;
    font-weight: 500;
}

/* Info Box */
.drp-infobox {
    background: rgba(23, 32, 54, 0.85);
    border: 1px solid #2b3a5a;
    border-left: 4px solid #facc15;
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.88rem;
    color: #e2e8f0;
    margin: 0.5rem 0 0.85rem 0;
}

/* Completion Alarm Modal/Banner */
.drp-alarm-box {
    background: linear-gradient(135deg, rgba(250, 204, 21, 0.18) 0%, rgba(16, 185, 129, 0.15) 100%);
    border: 2px solid #facc15;
    border-radius: 12px;
    padding: 0.95rem 1.2rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 0 28px rgba(250, 204, 21, 0.22);
    animation: drpPulseBorder 1.5s ease-in-out infinite;
}
@keyframes drpPulseBorder {
    0%, 100% { box-shadow: 0 0 12px rgba(250, 204, 21, 0.20); }
    50% { box-shadow: 0 0 28px rgba(250, 204, 21, 0.48); }
}

/* Full-screen Circular Loading Overlay */
.drp-loading-backdrop {
    position: fixed;
    inset: 0;
    z-index: 999999;
    background: rgba(7, 11, 20, 0.84);
    backdrop-filter: blur(6px);
    display: flex;
    align-items: center;
    justify-content: center;
}
.drp-loading-modal {
    background: #131b2e;
    border: 2px solid #facc15;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    max-width: 460px;
    width: 90%;
    text-align: center;
    box-shadow: 0 20px 55px rgba(0, 0, 0, 0.7), 0 0 35px rgba(250, 204, 21, 0.22);
}
.drp-circle-spinner {
    width: 72px;
    height: 72px;
    margin: 0 auto 1.15rem auto;
    border-radius: 50%;
    border: 6px solid rgba(250, 204, 21, 0.16);
    border-top-color: #facc15;
    border-right-color: #fde047;
    animation: drpSpin 0.85s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite;
}
@keyframes drpSpin {
    to { transform: rotate(360deg); }
}
.drp-loading-title {
    color: #f8fafc;
    font-size: 1.15rem;
    font-weight: 800;
    margin-bottom: 0.4rem;
}
.drp-loading-detail {
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.45;
}
.drp-loading-tag {
    display: inline-block;
    margin-top: 0.85rem;
    padding: 0.2rem 0.7rem;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #facc15;
    background: rgba(250, 204, 21, 0.14);
    border: 1px solid rgba(250, 204, 21, 0.35);
    border-radius: 999px;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization, Loading Overlay & Continuous Beep-Beep Alarm
# ---------------------------------------------------------------------------
if "alarm_active" not in st.session_state:
    st.session_state["alarm_active"] = False
if "alarm_title" not in st.session_state:
    st.session_state["alarm_title"] = ""
if "alarm_msg" not in st.session_state:
    st.session_state["alarm_msg"] = ""
if "alarm_nonce" not in st.session_state:
    st.session_state["alarm_nonce"] = 0

loading_overlay_slot = st.empty()


@contextlib.contextmanager
def circular_loading_popup(title: str, detail: str = "Mohon tunggu hingga komputasi WSL2 selesai..."):
    """Full-screen translucent modal overlay with an animated circular amber spinner."""
    loading_overlay_slot.markdown(
        f"""
        <div class="drp-loading-backdrop">
            <div class="drp-loading-modal">
                <div class="drp-circle-spinner"></div>
                <div class="drp-loading-title">{title}</div>
                <div class="drp-loading-detail">{detail}</div>
                <div class="drp-loading-tag">COMPUTING ON WSL2...</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        yield
    finally:
        loading_overlay_slot.empty()


def trigger_completion_alarm(title: str, message: str) -> None:
    """Activates continuous Web Audio 'beep-beep' alarm until user clicks 'OK — Stop Alarm'."""
    st.session_state["alarm_active"] = True
    st.session_state["alarm_title"] = title
    st.session_state["alarm_msg"] = message
    st.session_state["alarm_nonce"] = int(st.session_state.get("alarm_nonce", 0)) + 1


def _dismiss_alarm_callback() -> None:
    st.session_state["alarm_active"] = False


def render_alarm_banner(slot: Any) -> None:
    """Renders completion banner + Web Audio continuous 1.5s 'beep-beep' loop if active."""
    if not st.session_state.get("alarm_active", False):
        return
    nonce = st.session_state.get("alarm_nonce", 1)
    title = st.session_state.get("alarm_title", "Proses Selesai")
    msg = st.session_state.get("alarm_msg", "")

    with slot:
        st.markdown(
            f"""
            <div class="drp-alarm-box">
                <div style="display:flex;align-items:center;justify-content:space-between;gap:0.75rem;flex-wrap:wrap;">
                    <div>
                        <div style="color:#facc15;font-weight:800;font-size:1.05rem;">
                            🔔 SELESAI: {title}
                        </div>
                        <div style="color:#f8fafc;font-size:0.88rem;margin-top:0.2rem;">
                            {msg}
                        </div>
                        <div style="color:#94a3b8;font-size:0.76rem;margin-top:0.25rem;">
                            Alarm suara <b>beep-beep</b> berbunyi setiap 1,5 detik sampai Anda menekan tombol <b>OK — Stop Alarm</b>.
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "🔕 OK — Stop Alarm",
            key=f"btn_stop_alarm_{nonce}",
            type="primary",
            use_container_width=True,
            on_click=_dismiss_alarm_callback,
        )
        # Web Audio API continuous "beep-beep" every 1500 ms; cleans up immediately on unmount
        components.html(
            f"""
            <script>
            (function() {{
                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                if (!AudioCtx) return;
                const ctx = new AudioCtx();

                function singleTone(freq, startOffset, duration, peakGain) {{
                    const osc = ctx.createOscillator();
                    const gain = ctx.createGain();
                    osc.type = "sine";
                    osc.frequency.setValueAtTime(freq, ctx.currentTime + startOffset);
                    gain.gain.setValueAtTime(0.0001, ctx.currentTime + startOffset);
                    gain.gain.exponentialRampToValueAtTime(peakGain, ctx.currentTime + startOffset + 0.015);
                    gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + startOffset + duration);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start(ctx.currentTime + startOffset);
                    osc.stop(ctx.currentTime + startOffset + duration + 0.02);
                }}

                function playBeepBeep() {{
                    if (ctx.state === "suspended") {{
                        ctx.resume().catch(() => {{}});
                    }}
                    // Classic double "beep-beep" alert
                    singleTone(880, 0.00, 0.13, 0.22);
                    singleTone(1046.5, 0.19, 0.15, 0.24);
                }}

                // Unlock audio context if browser requires gesture sync
                try {{
                    if (window.parent && window.parent.document) {{
                        window.parent.document.addEventListener("pointerdown", function unlock() {{
                            if (ctx.state === "suspended") ctx.resume();
                        }}, {{ once: true }});
                    }}
                }} catch (e) {{}}

                playBeepBeep();
                const timerId = setInterval(playBeepBeep, 1500);

                function cleanup() {{
                    clearInterval(timerId);
                    try {{ ctx.close(); }} catch (e) {{}}
                }}
                window.addEventListener("pagehide", cleanup);
                window.addEventListener("beforeunload", cleanup);
                window.addEventListener("unload", cleanup);
            }})();
            // nonce={nonce}
            </script>
            """,
            height=0,
        )


# ---------------------------------------------------------------------------
# Cached Lazy Sub-Volume Readers (Fast UI Preview without Full-Stack RAM Load)
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=6, show_spinner=False)
def cached_crop_sequence(
    folder: str,
    prefix: str,
    file_count: int,
    x0: int,
    y0: int,
    z0: int,
    nx: int,
    ny: int,
    nz: int,
) -> np.ndarray:
    scan = eng.scan_image_sequence_folder(folder, prefix_filter=prefix)
    if not scan["valid"]:
        raise RuntimeError(scan["error"])
    return eng.crop_image_sequence_lazy(
        scan["files"],
        x0=x0,
        y0=y0,
        z0=z0,
        nx=nx,
        ny=ny,
        nz=nz,
        is_multipage_tiff=scan["is_multipage_tiff"],
    )


@st.cache_data(max_entries=6, show_spinner=False)
def cached_crop_raw(
    raw_path_str: str,
    file_mtime: float,
    x0: int,
    y0: int,
    z0: int,
    nx: int,
    ny: int,
    nz: int,
    dims: tuple[int, int, int],
    dtype: str,
) -> np.ndarray:
    _ = file_mtime
    return eng.crop_raw_subvolume(
        raw_path_str, x0=x0, y0=y0, z0=z0, nx=nx, ny=ny, nz=nz, dims=dims, dtype=dtype
    )


# ---------------------------------------------------------------------------
# Sidebar — Universal Input Scanner, Solver Paths & Active Sub-Sample Manager
# ---------------------------------------------------------------------------
default_seq_dir = (
    "/mnt/d/Geotom/Recon_kering"
    if Path("/mnt/d/Geotom/Recon_kering").exists()
    else "/mnt/d/Geotom/UAS_Kirby"
)
default_raw_dir = "/mnt/d/Geotom/UAS_Kirby"

with st.sidebar:
    st.markdown("### ⚙️ Universal Data Input (WSL2)")
    input_source = st.radio(
        "Sumber Data 3D Batuan",
        options=["BMP / TIFF Image Sequence (Folder)", "3D Raw Volume (.raw)"],
        index=0 if not Path(default_raw_dir).exists() else 1,
        help="Pilih folder slice 2D (.bmp/.tif/.tiff/.png) atau folder volume 3D (.raw).",
    )

    source_ready = False
    orig_nx, orig_ny, orig_nz = 1000, 1000, 1000
    bytes_per_vox = 1
    seq_scan: dict[str, Any] = {}
    ext_bin_scan: dict[str, Any] = {}
    raw_primary_path: Path | None = None
    raw_gray_path: Path | None = None
    raw_dtype = "uint8"
    seq_role = "Auto"
    raw_single_role = "Pre-Segmented Binary (.raw)"

    if input_source == "BMP / TIFF Image Sequence (Folder)":
        seq_folder = st.text_input("Folder Image Sequence (WSL2)", value=default_seq_dir)
        seq_prefix = st.text_input(
            "Filter Prefix Nama File (opsional)",
            value="",
            placeholder="contoh: gambar__rec atau slice_",
        )
        seq_scan = eng.scan_image_sequence_folder(seq_folder, prefix_filter=seq_prefix)
        if not seq_scan["valid"]:
            st.error(seq_scan["error"])
        else:
            source_ready = True
            orig_nx, orig_ny, orig_nz = seq_scan["dims"]
            st.success(
                f"Terdeteksi **{orig_nx} × {orig_ny} × {orig_nz}** slice "
                f"({seq_scan['ext_summary']}, {seq_scan['total_disk_mb']} MB)"
            )
            default_role_idx = 1 if seq_scan["is_binary_like"] else 0
            seq_role = st.selectbox(
                "Tipe Intensitas Folder Utama",
                options=[
                    "Grayscale CT → Segmentasi Otsu / Threshold",
                    "Pre-Segmented Binary / Multi-Phase Image",
                ],
                index=default_role_idx,
            )
            use_ext_bin_seq = st.checkbox(
                "Sandingkan dengan Folder Binary Terpisah",
                value=False,
                help="Aktifkan jika Anda memiliki folder binary hasil segmentasi terpisah dengan ukuran sama.",
            )
            if use_ext_bin_seq:
                default_bin_seq = (
                    "/mnt/d/Geotom/original_sat1"
                    if Path("/mnt/d/Geotom/original_sat1").exists()
                    else seq_folder
                )
                ext_bin_folder = st.text_input("Folder Sequence Binary", value=default_bin_seq)
                ext_bin_scan = eng.scan_image_sequence_folder(ext_bin_folder)
                if not ext_bin_scan["valid"]:
                    st.warning(ext_bin_scan["error"])
    else:
        raw_folder = st.text_input("Folder Data .raw (WSL2)", value=default_raw_dir)
        raw_scan = eng.scan_raw_folder(raw_folder)
        if not raw_scan["valid"]:
            st.error(raw_scan["error"])
        else:
            raw_items = raw_scan["files"]
            raw_names = [it["name"] for it in raw_items]
            # Smart default selection (keep Kirby binary + grayscale pairing automatic if present)
            bin_idx = next(
                (i for i, n in enumerate(raw_names) if "bin" in n.lower()),
                0,
            )
            prim_name = st.selectbox(
                "File .raw Utama (Binary atau Grayscale)",
                options=raw_names,
                index=bin_idx,
            )
            prim_item = raw_items[raw_names.index(prim_name)]
            raw_primary_path = prim_item["path"]

            gray_opts = ["(Tidak Ada — Gunakan 1 File .raw Saja)"] + raw_names
            default_gray_idx = 0
            for i, n in enumerate(raw_names, start=1):
                if ("gray" in n.lower() or "filter" in n.lower()) and n != prim_name:
                    default_gray_idx = i
                    break
            sec_name = st.selectbox(
                "File .raw Pembanding Grayscale (opsional)",
                options=gray_opts,
                index=default_gray_idx,
            )
            if sec_name != gray_opts[0]:
                raw_gray_path = raw_items[raw_names.index(sec_name)]["path"]
            else:
                raw_single_role = st.selectbox(
                    "Peran File .raw Utama",
                    options=[
                        "Pre-Segmented Binary (.raw)",
                        "Grayscale (.raw) → Segmentasi Otsu / Threshold",
                    ],
                    index=0 if "bin" in prim_name.lower() else 1,
                )

            raw_dtype = st.selectbox("Tipe Data Voxel (.raw)", options=["uint8", "uint16", "float32"], index=0)
            bytes_per_vox = {"uint8": 1, "uint16": 2, "float32": 4}[raw_dtype]
            inferred_n = prim_item["inferred_cube"].get(raw_dtype)
            def_dim = int(inferred_n) if inferred_n else 1000

            dc1, dc2, dc3 = st.columns(3)
            orig_nx = int(dc1.number_input("Nx Asli", min_value=16, max_value=4096, value=def_dim, step=10))
            orig_ny = int(dc2.number_input("Ny Asli", min_value=16, max_value=4096, value=def_dim, step=10))
            orig_nz = int(dc3.number_input("Nz Asli", min_value=16, max_value=4096, value=def_dim, step=10))

            expected_bytes = orig_nx * orig_ny * orig_nz * bytes_per_vox
            if prim_item["size_bytes"] < expected_bytes:
                st.error(
                    f"Ukuran file `{prim_name}` ({prim_item['size_bytes']:,} B) lebih kecil dari "
                    f"`Nx*Ny*Nz*{bytes_per_vox}` ({expected_bytes:,} B). Sesuaikan dimensi/dtype."
                )
            else:
                source_ready = True
                if inferred_n:
                    st.caption(f"Auto-detected kubus `{inferred_n}³` ({prim_item['size_mb']} MB).")

    st.divider()
    st.markdown("### 🔬 Resolusi & Konvensi Pori")
    vc1, vc2 = st.columns([1.1, 1.0])
    voxel_um = float(
        vc1.number_input("Resolusi Voxel (µm)", min_value=0.05, max_value=200.0, value=2.25, step=0.05)
    )
    pore_is_zero = vc2.checkbox(
        "Gelap / 0 = Pori",
        value=True,
        help="Centang jika pori bernilai gelap/0 (standar CT grayscale & binary Kirby). Matikan jika putih/255 = pori.",
    )
    work_root = Path(
        st.text_input("Folder Output Kerja (Workspace)", value="/mnt/d/Geotom/UAS_Kirby/workspace")
    )
    work_root.mkdir(parents=True, exist_ok=True)

    st.divider()
    st.markdown("### 🛠️ Path Solver Lokal (WSL2)")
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
    st.markdown("### 📦 Sub-Sampel Aktif")
    existing_subs = sorted(
        [p.name for p in work_root.iterdir() if p.is_dir() and (p / "pore_mask.npy").exists()],
        key=eng.natural_sort_key,
    )
    if "active_sub" not in st.session_state:
        st.session_state["active_sub"] = existing_subs[0] if existing_subs else "Sub_01"

    if existing_subs:
        cur_idx = (
            existing_subs.index(st.session_state["active_sub"])
            if st.session_state["active_sub"] in existing_subs
            else 0
        )
        picked_sub = st.selectbox("Pilih Sub-Sampel Tersimpan", options=existing_subs, index=cur_idx)
        if picked_sub != st.session_state["active_sub"]:
            st.session_state["active_sub"] = picked_sub
        sub_name = st.session_state["active_sub"]
    else:
        sub_name = st.text_input("Nama Sub-Sampel Aktif", value=st.session_state["active_sub"])
        st.session_state["active_sub"] = sub_name


# ---------------------------------------------------------------------------
# Workspace Helpers & Reusable Pore Modeling Variation Widget
# ---------------------------------------------------------------------------
def get_sub_dir(name: str) -> Path:
    d = work_root / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_summary(name: str) -> dict[str, Any]:
    p = get_sub_dir(name) / "summary.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"sub_name": name}


def save_summary(name: str, updates: dict[str, Any]) -> dict[str, Any]:
    s = load_summary(name)
    s.update(updates)
    (get_sub_dir(name) / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


def get_sub_dimensions(name: str) -> tuple[int, int, int, float, int]:
    """Returns exact (nx, ny, nz, voxel_um, nphase) for a saved sub-sample without assuming 100^3."""
    sdir = get_sub_dir(name)
    summ = load_summary(name)
    vox = float(summ.get("voxel_um", voxel_um))
    nph = int(summ.get("nphase", 2))
    mask_p = sdir / "pore_mask.npy"
    if mask_p.exists():
        shape_zyx = np.load(mask_p, mmap_mode="r").shape
        return int(shape_zyx[2]), int(shape_zyx[1]), int(shape_zyx[0]), vox, nph
    raw_sz = summ.get("size", 100)
    fallback_n = int(raw_sz) if isinstance(raw_sz, (int, float)) else 100
    nx_s = int(summ.get("nx", fallback_n))
    ny_s = int(summ.get("ny", fallback_n))
    nz_s = int(summ.get("nz", fallback_n))
    return nx_s, ny_s, nz_s, vox, nph


def style_dark_axes(fig: plt.Figure, axes_list: list[Any]) -> None:
    """Applies clean dark/slate styling with amber highlights to Matplotlib figures."""
    fig.patch.set_facecolor("#131b2e")
    for ax in axes_list:
        ax.set_facecolor("#0f1626")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#2b3a5a")


def render_pore_variation_widget(context_key: str, current_sub: str) -> None:
    """
    Reusable 'Pore Modeling Variation' expander widget placed across Material, Resistivity,
    Elasticity, Permeability, and PNM tabs.
    """
    sdir = get_sub_dir(current_sub)
    mask_path = sdir / "pore_mask.npy"
    if not mask_path.exists():
        return

    with st.expander(
        f"🧬 Pore Modeling Variation — Buat Variasi Struktur Pori dari `{current_sub}`",
        expanded=False,
    ):
        st.caption(
            "Simulasikan efek diagenesis (pelarutan/sementasi), penghalusan morfologi, atau rekahan mikro planar "
            "(micro-fracture), simpan otomatis sebagai sub-sampel baru (`Data_*.txt`, `.dat`, `.vti`), lalu bandingkan di Tab 5."
        )
        vc1, vc2, vc3 = st.columns([1.5, 1.1, 1.3])
        var_type = vc1.selectbox(
            "Jenis Modifikasi Struktur Pori",
            options=[
                "Dissolution (Pore Dilation)",
                "Cementation (Pore Erosion)",
                "Morphological Opening",
                "Morphological Closing",
                "Synthetic Planar Micro-Fracture",
            ],
            key=f"pvar_type_{context_key}",
        )

        iters = 1
        frac_plane = "XY (Normal Z)"
        frac_ap = 2
        frac_pos = 50
        suffix_map = {
            "Dissolution (Pore Dilation)": "diss",
            "Cementation (Pore Erosion)": "cem",
            "Morphological Opening": "open",
            "Morphological Closing": "close",
            "Synthetic Planar Micro-Fracture": "frac",
        }

        if var_type == "Synthetic Planar Micro-Fracture":
            frac_plane = vc2.selectbox(
                "Bidang Rekahan",
                options=["XY (Normal Z)", "XZ (Normal Y)", "YZ (Normal X)"],
                key=f"pvar_plane_{context_key}",
            )
            fc1, fc2 = st.columns(2)
            frac_ap = int(
                fc1.slider("Aperture Rekahan (voxel)", 1, 8, 2, key=f"pvar_ap_{context_key}")
            )
            frac_pos = int(
                fc2.slider("Posisi Bidang (%)", 10, 90, 50, step=5, key=f"pvar_pos_{context_key}")
            )
            plane_short = frac_plane.split()[0]
            suggested_name = f"{current_sub}_frac{plane_short}{frac_ap}"
        else:
            iters = int(
                vc2.slider("Radius / Iterasi (voxel)", 1, 5, 1, key=f"pvar_iter_{context_key}")
            )
            suggested_name = f"{current_sub}_{suffix_map[var_type]}{iters}"

        new_var_name = vc3.text_input(
            "Nama Sub-Sampel Variasi Baru",
            value=suggested_name,
            key=f"pvar_name_{context_key}",
        ).strip()

        activate_after = st.checkbox(
            "Langsung aktifkan sub-sampel variasi ini setelah dibuat",
            value=True,
            key=f"pvar_act_{context_key}",
        )

        if st.button(
            f"⚡ Generate & Simpan Variasi `{new_var_name}`",
            key=f"pvar_btn_{context_key}",
            type="secondary",
            use_container_width=True,
        ):
            if not new_var_name:
                st.error("Nama sub-sampel variasi tidak boleh kosong.")
            else:
                with circular_loading_popup(
                    f"Membangun Variasi Pori: {new_var_name}",
                    f"Menerapkan {var_type} pada {current_sub} serta mengekspor Data.txt, Palabos .dat & ParaView .vti...",
                ):
                    base_mask = np.load(mask_path)
                    base_summ = load_summary(current_sub)
                    sub_vox = float(base_summ.get("voxel_um", voxel_um))
                    phi_before = float(base_mask.mean()) * 100.0

                    new_mask, desc = eng.apply_pore_variation(
                        base_mask,
                        variation_type=var_type,
                        iterations=iters,
                        fracture_plane=frac_plane,
                        fracture_aperture=frac_ap,
                        fracture_pos_pct=frac_pos,
                    )
                    phi_after = float(new_mask.mean()) * 100.0

                    eng.save_subvolume_bundle(
                        sub_dir=get_sub_dir(new_var_name),
                        sub_name=new_var_name,
                        pore_mask=new_mask,
                        voxel_um=sub_vox,
                        extra_summary={
                            "parent_sample": current_sub,
                            "variation_type": desc,
                            "porosity_parent_pct": round(phi_before, 3),
                            "porosity_delta_pct": round(phi_after - phi_before, 3),
                            "x0": base_summ.get("x0"),
                            "y0": base_summ.get("y0"),
                            "z0": base_summ.get("z0"),
                        },
                    )
                    if activate_after:
                        st.session_state["active_sub"] = new_var_name

                trigger_completion_alarm(
                    f"Variasi Pori `{new_var_name}` Berhasil Dibuat",
                    f"{desc} | Porositas berubah dari {phi_before:.2f}% → {phi_after:.2f}% "
                    f"(Δφ = {phi_after - phi_before:+.2f}%).",
                )
                if activate_after:
                    st.rerun()


# ---------------------------------------------------------------------------
# Hero Header & Top Completion Alarm Slot
# ---------------------------------------------------------------------------
active_nx, active_ny, active_nz, active_vox, active_nphase = get_sub_dimensions(sub_name)
has_active_bundle = (get_sub_dir(sub_name) / "pore_mask.npy").exists()
active_badge_txt = (
    f"Active: {sub_name} ({active_nx}×{active_ny}×{active_nz}, {active_nphase}-Phase)"
    if has_active_bundle
    else f"Target: {sub_name} (Belum Diekstrak)"
)

st.markdown(
    f"""
    <div class="drp-hero">
        <div>
            <div style="display:flex;align-items:center;gap:0.55rem;flex-wrap:wrap;">
                <h1 class="drp-hero-title">Geotom DRP Localhost Studio</h1>
                <span class="drp-badge">v2.0 Universal Edition</span>
                <span class="drp-badge drp-badge-cyan">{active_badge_txt}</span>
            </div>
            <p class="drp-hero-sub">
                Universal 3D Rock Physics Workbench: Lazy BMP/TIFF &amp; .raw Slicing • Octave <code>m3phase</code> •
                Material PSD/GSD • Garboczi <code>elas3d_mpi.f</code>, <code>amodel.f</code> &amp; Palabos LBM • PNM &amp; ParaView
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top-level slot populated at end of script so alarms appear immediately on the same run
alarm_banner_slot = st.container()


# ---------------------------------------------------------------------------
# 5 Main Navigation Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Universal Slicing, Otsu & m3phase",
    "2. Material Analysis (Porosity, PSD & GSD)",
    "3. Physics Solvers (amodel, Garboczi & Palabos)",
    "4. Pore Network Model (PNM & VTK)",
    "5. Multi-Sample Rekap & ParaView .vti",
])


# ===========================================================================
# TAB 1: Universal Slicing, Telemetry, Otsu Validation & Octave m3phase
# ===========================================================================
with tab1:
    st.subheader("1. Universal 3D Sub-Volume Slicing & Segmentasi")

    if not source_ready:
        st.warning("Sumber data belum siap. Periksa path folder BMP/TIFF atau file `.raw` di sidebar kiri.")
    else:
        # --- Flexible Slicing Controls (Lock Cube vs Non-Cube) ---
        ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.2, 1.4, 2.4])
        lock_cube = ctrl_c1.checkbox("🔒 Lock Cube (nx = ny = nz)", value=True)
        target_sub = ctrl_c2.text_input(
            "Nama Sub-Sampel Simpan",
            value=st.session_state.get("csub", sub_name),
        ).strip() or "Sub_01"

        max_cube_dim = max(16, min(orig_nx, orig_ny, orig_nz))
        if lock_cube:
            preset_cubes = [n for n in (50, 64, 100, 128, 150, 200, 256) if n <= max_cube_dim]
            if not preset_cubes:
                preset_cubes = [max_cube_dim]
            def_cube = 100 if 100 in preset_cubes else preset_cubes[len(preset_cubes) // 2]
            with ctrl_c3:
                sc_a, sc_b = st.columns([1.1, 1.1])
                quick_n = sc_a.selectbox("Preset Ukuran Kubus", options=preset_cubes, index=preset_cubes.index(def_cube))
                cube_n = int(
                    sc_b.number_input(
                        "Ukuran Kubus Kustom (N)",
                        min_value=16,
                        max_value=max_cube_dim,
                        value=int(quick_n),
                        step=4,
                    )
                )
            sub_nx = sub_ny = sub_nz = cube_n
        else:
            with ctrl_c3:
                nc1, nc2, nc3 = st.columns(3)
                sub_nx = int(
                    nc1.number_input("nx (X)", min_value=16, max_value=orig_nx, value=min(100, orig_nx), step=4)
                )
                sub_ny = int(
                    nc2.number_input("ny (Y)", min_value=16, max_value=orig_ny, value=min(100, orig_ny), step=4)
                )
                sub_nz = int(
                    nc3.number_input("nz (Z / Slices)", min_value=16, max_value=orig_nz, value=min(100, orig_nz), step=4)
                )

        max_x0 = max(0, orig_nx - sub_nx)
        max_y0 = max(0, orig_ny - sub_ny)
        max_z0 = max(0, orig_nz - sub_nz)

        # Quick Coordinate Positioning Bar
        qp1, qp2, qp3, qp4, qp5 = st.columns(5)
        if qp1.button("🎯 Center ROI", use_container_width=True):
            st.session_state.update({
                "cx": max_x0 // 2,
                "cy": max_y0 // 2,
                "cz": max_z0 // 2,
            })
        if qp2.button("📐 Origin (0, 0, 0)", use_container_width=True):
            st.session_state.update({"cx": 0, "cy": 0, "cz": 0})
        if qp3.button("Preset Sub1", use_container_width=True):
            st.session_state.update({
                "cx": min(100, max_x0),
                "cy": min(100, max_y0),
                "cz": min(450, max_z0) if orig_nz >= 550 else max_z0 // 4,
                "csub": "Sub_01",
            })
        if qp4.button("Preset Sub2", use_container_width=True):
            st.session_state.update({
                "cx": min(450, max_x0) if orig_nx >= 550 else max_x0 // 2,
                "cy": min(450, max_y0) if orig_ny >= 550 else max_y0 // 2,
                "cz": min(450, max_z0) if orig_nz >= 550 else max_z0 // 2,
                "csub": "Sub_02",
            })
        if qp5.button("Preset Sub3", use_container_width=True):
            st.session_state.update({
                "cx": min(750, max_x0) if orig_nx >= 850 else int(max_x0 * 0.75),
                "cy": min(200, max_y0) if orig_ny >= 300 else int(max_y0 * 0.35),
                "cz": min(450, max_z0) if orig_nz >= 550 else int(max_z0 * 0.75),
                "csub": "Sub_03",
            })

        xc1, xc2, xc3 = st.columns(3)
        x0 = (
            int(xc1.slider("Koordinat Awal X0", 0, max_x0, min(st.session_state.get("cx", max_x0 // 2), max_x0)))
            if max_x0 > 0
            else 0
        )
        y0 = (
            int(xc2.slider("Koordinat Awal Y0", 0, max_y0, min(st.session_state.get("cy", max_y0 // 2), max_y0)))
            if max_y0 > 0
            else 0
        )
        z0 = (
            int(xc3.slider("Slice Awal Z0", 0, max_z0, min(st.session_state.get("cz", max_z0 // 2), max_z0)))
            if max_z0 > 0
            else 0
        )

        # --- Volume Telemetry Cards (Original vs Sub-Sampling) ---
        telem = eng.compute_volume_telemetry(
            orig_dims=(orig_nx, orig_ny, orig_nz),
            sub_dims=(sub_nx, sub_ny, sub_nz),
            origin=(x0, y0, z0),
            voxel_um=voxel_um,
            bytes_per_voxel=bytes_per_vox,
        )
        slice_file_hint = ""
        if input_source == "BMP / TIFF Image Sequence (Folder)" and not seq_scan.get("is_multipage_tiff"):
            f_start = seq_scan["files"][z0].name
            f_end = seq_scan["files"][z0 + sub_nz - 1].name
            slice_file_hint = f"Files: {f_start} → {f_end}"
        else:
            slice_file_hint = f"Z-index: {telem['z_range'][0]} .. {telem['z_range'][1]}"

        shape_tag = "CUBE" if telem["is_cube"] else "NON-CUBE 3D"
        st.markdown(
            f"""
            <div class="drp-telemetry-grid">
                <div class="drp-tcard">
                    <div class="drp-tcard-label">Dimensi Volume Asli</div>
                    <div class="drp-tcard-val">{orig_nx} × {orig_ny} × {orig_nz}</div>
                    <div class="drp-tcard-sub">
                        Fisik: {telem['orig_mm'][0]:.2f} × {telem['orig_mm'][1]:.2f} × {telem['orig_mm'][2]:.2f} mm
                    </div>
                </div>
                <div class="drp-tcard">
                    <div class="drp-tcard-label">Ukuran Sub-Sampling ({shape_tag})</div>
                    <div class="drp-tcard-val">{sub_nx} × {sub_ny} × {sub_nz}</div>
                    <div class="drp-tcard-sub">
                        {telem['sub_voxels']:,} vox ({telem['sub_pct']:.3f}% dari asli)
                    </div>
                </div>
                <div class="drp-tcard">
                    <div class="drp-tcard-label">Ukuran Fisik Sub-Box</div>
                    <div class="drp-tcard-val">{telem['sub_um'][0]:.1f} × {telem['sub_um'][1]:.1f} × {telem['sub_um'][2]:.1f} µm</div>
                    <div class="drp-tcard-sub">
                        Resolusi: {voxel_um:.2f} µm / voxel
                    </div>
                </div>
                <div class="drp-tcard">
                    <div class="drp-tcard-label">Rentang Koordinat &amp; Slice Aktif</div>
                    <div class="drp-tcard-val">X[{telem['x_range'][0]}..{telem['x_range'][1]}] Y[{telem['y_range'][0]}..{telem['y_range'][1]}]</div>
                    <div class="drp-tcard-sub">{slice_file_hint}</div>
                </div>
                <div class="drp-tcard">
                    <div class="drp-tcard-label">Estimasi Memori (RAM)</div>
                    <div class="drp-tcard-val">{telem['sub_ram_mb']:.2f} MB (Sub)</div>
                    <div class="drp-tcard-sub">
                        Stack Asli: {telem['orig_ram_mb']:.1f} MB | Solver: ~{telem['solver_est_mb']:.0f} MB
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # --- Lazy Extraction of Active ROI ---
        gray_sub: np.ndarray | None = None
        ext_pore_mask: np.ndarray | None = None

        if input_source == "BMP / TIFF Image Sequence (Folder)":
            vol_primary = cached_crop_sequence(
                seq_scan["folder"],
                seq_prefix,
                seq_scan["n_files"],
                x0,
                y0,
                z0,
                sub_nx,
                sub_ny,
                sub_nz,
            )
            if seq_role.startswith("Grayscale"):
                gray_sub = vol_primary
            else:
                ext_pore_mask = eng.to_pore_mask(vol_primary, pore_is_zero=pore_is_zero)
                # Also keep raw intensity array if user wants discrete ms3phase mapping
                gray_sub = vol_primary if len(seq_scan.get("sample_unique", [])) > 2 else None

            if ext_bin_scan.get("valid"):
                bx_o, by_o, bz_o = ext_bin_scan["dims"]
                if x0 + sub_nx <= bx_o and y0 + sub_ny <= by_o and z0 + sub_nz <= bz_o:
                    bin_seq_vol = cached_crop_sequence(
                        ext_bin_scan["folder"],
                        "",
                        ext_bin_scan["n_files"],
                        x0,
                        y0,
                        z0,
                        sub_nx,
                        sub_ny,
                        sub_nz,
                    )
                    ext_pore_mask = eng.to_pore_mask(bin_seq_vol, pore_is_zero=pore_is_zero)
        else:
            assert raw_primary_path is not None
            orig_dims = (orig_nx, orig_ny, orig_nz)
            vol_primary = cached_crop_raw(
                str(raw_primary_path),
                raw_primary_path.stat().st_mtime,
                x0,
                y0,
                z0,
                sub_nx,
                sub_ny,
                sub_nz,
                orig_dims,
                raw_dtype,
            )
            if raw_gray_path is not None and raw_gray_path.exists():
                ext_pore_mask = eng.to_pore_mask(vol_primary, pore_is_zero=pore_is_zero)
                gray_sub = cached_crop_raw(
                    str(raw_gray_path),
                    raw_gray_path.stat().st_mtime,
                    x0,
                    y0,
                    z0,
                    sub_nx,
                    sub_ny,
                    sub_nz,
                    orig_dims,
                    raw_dtype,
                )
            else:
                if raw_single_role.startswith("Grayscale"):
                    gray_sub = vol_primary
                else:
                    ext_pore_mask = eng.to_pore_mask(vol_primary, pore_is_zero=pore_is_zero)

        # --- Otsu / Manual Thresholding & Active Mask Selection ---
        otsu_t: int | None = None
        otsu_mask: np.ndarray | None = None
        phi_otsu: float | None = None
        active_thresh: int | None = None

        if gray_sub is not None:
            otsu_t = eng.compute_otsu_threshold(gray_sub)
            tc1, tc2, tc3 = st.columns([1.3, 1.5, 1.4])
            thresh_mode = tc1.radio(
                "Metode Segmentasi Grayscale",
                options=["Auto Otsu (3D)", "Manual Threshold"],
                horizontal=True,
            )
            if thresh_mode == "Manual Threshold":
                active_thresh = int(tc2.slider("Nilai Threshold (0..255)", 1, 254, int(otsu_t)))
            else:
                active_thresh = int(otsu_t)
                tc2.info(f"Auto 3D Otsu Threshold = **{otsu_t}**")

            otsu_mask = eng.to_pore_mask(gray_sub, pore_is_zero=pore_is_zero, threshold=active_thresh)
            phi_otsu = float(otsu_mask.mean()) * 100.0

            if ext_pore_mask is not None:
                mask_choice = tc3.selectbox(
                    "Masker Pori Utama yang Disimpan",
                    options=["Binary File / Folder", "Hasil Segmentasi Grayscale (Otsu/Manual)"],
                    index=0,
                )
                pore_mask = ext_pore_mask if mask_choice.startswith("Binary") else otsu_mask
            else:
                pore_mask = otsu_mask
        else:
            assert ext_pore_mask is not None
            pore_mask = ext_pore_mask

        phi_bin = float(pore_mask.mean()) * 100.0

        # Metrics & Interactive 2D Z-Slice Preview
        slice_idx = st.slider("Preview Slice Z (Lokal di dalam Sub-Box)", 0, sub_nz - 1, sub_nz // 2)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Porositas Aktif (φ)", f"{phi_bin:.2f} %")
        mc2.metric("Fraksi Matriks Padat", f"{100.0 - phi_bin:.2f} %")
        if gray_sub is not None and phi_otsu is not None:
            mc3.metric("Threshold Grayscale (T)", f"{active_thresh} (Otsu={otsu_t})")
            mc4.metric("Porositas Segmentasi Grayscale", f"{phi_otsu:.2f} %")
        else:
            mc3.metric("Mode Input", "Pre-Segmented Binary")
            mc4.metric("Slice Global Z", f"{z0 + slice_idx}")

        panels: list[tuple[np.ndarray, str, str]] = []
        if gray_sub is not None:
            panels.append((gray_sub[slice_idx], f"Grayscale Slice (Z={z0 + slice_idx})", "gray"))
        if otsu_mask is not None and phi_otsu is not None:
            panels.append(
                (otsu_mask[slice_idx], f"Otsu / Threshold (T={active_thresh}, φ={phi_otsu:.1f}%)", "binary_r")
            )
        if ext_pore_mask is not None:
            phi_ext = float(ext_pore_mask.mean()) * 100.0
            panels.append((ext_pore_mask[slice_idx], f"Pre-Segmented Binary (φ={phi_ext:.1f}%)", "binary_r"))

        fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), dpi=140)
        axes_arr = [axes] if len(panels) == 1 else list(axes)
        style_dark_axes(fig, axes_arr)
        for ax, (img2d, ttl, cmap_name) in zip(axes_arr, panels):
            ax.imshow(img2d, cmap=cmap_name)
            ax.set_title(ttl, fontsize=10, fontweight="bold")
            ax.axis("off")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        if st.button(
            f"💾 Simpan & Ekspor Sub-Sampel `{target_sub}` (.npy, Data.txt, Palabos .dat & ParaView .vti)",
            type="primary",
            use_container_width=True,
        ):
            sdir = get_sub_dir(target_sub)
            with circular_loading_popup(
                f"Mengekstrak & Menyimpan `{target_sub}`",
                f"Menulis volume {sub_nx}×{sub_ny}×{sub_nz} ke Fortran Data.txt (F-order), Palabos .dat, dan ParaView .vti...",
            ):
                eng.save_subvolume_bundle(
                    sub_dir=sdir,
                    sub_name=target_sub,
                    pore_mask=pore_mask,
                    voxel_um=voxel_um,
                    gray_sub=gray_sub,
                    extra_summary={
                        "input_source": input_source,
                        "orig_dims": f"{orig_nx}x{orig_ny}x{orig_nz}",
                        "x0": x0,
                        "y0": y0,
                        "z0": z0,
                        "otsu_threshold": active_thresh,
                        "porosity_otsu_pct": round(phi_otsu, 3) if phi_otsu is not None else None,
                    },
                )
                # Save preview figure for reports
                fig_save, ax_save = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), dpi=180)
                ax_save_list = [ax_save] if len(panels) == 1 else list(ax_save)
                for ax_s, (img2d, ttl, cmap_name) in zip(ax_save_list, panels):
                    ax_s.imshow(img2d, cmap=cmap_name)
                    ax_s.set_title(ttl, fontsize=10)
                    ax_s.axis("off")
                fig_save.tight_layout()
                fig_save.savefig(sdir / f"{target_sub}_poin2_segmentation.png", dpi=180)
                plt.close(fig_save)
                st.session_state["active_sub"] = target_sub
                st.session_state["csub"] = target_sub

            trigger_completion_alarm(
                f"Ekstraksi Sub-Sampel `{target_sub}` Selesai",
                f"Tersimpan di `{sdir}` ({sub_nx}×{sub_ny}×{sub_nz}, φ = {phi_bin:.2f}%, termasuk ParaView .vti).",
            )
            st.rerun()

    # -----------------------------------------------------------------------
    # Section 1D: Octave `m3phase` Binary / Grayscale to Numeric Converter
    # -----------------------------------------------------------------------
    st.divider()
    st.subheader("🔢 Konverter Binary / Grayscale ke Angka ala Octave `m3phase` & NIST Fortran")
    st.markdown(
        '<div class="drp-infobox">'
        "Konversi sub-sampel ke label fasa numerik <b>2-Fasa</b> maupun <b>3-Fasa</b> yang kompatibel langsung dengan "
        "skrip Octave <code>m3phase</code> / <code>ms3phase.m</code> serta solver Fortran NIST "
        "(<code>amodel.f</code> &amp; Garboczi <code>elas3d_mpi.f</code>), dalam format <b>1-Kolom Fortran (F-order)</b> "
        "maupun <b>4-Kolom (<code>i j k phase</code>)</b>."
        "</div>",
        unsafe_allow_html=True,
    )

    m3_target_dir = get_sub_dir(sub_name)
    m3_mask_file = m3_target_dir / "pore_mask.npy"
    m3_gray_file = m3_target_dir / "gray_sub.npy"

    if not m3_mask_file.exists():
        st.info(
            f"Simpan sub-sampel terlebih dahulu di bagian atas agar konverter `m3phase` dapat memproses `{sub_name}`."
        )
    else:
        m3_mask = np.load(m3_mask_file)
        m3_gray = np.load(m3_gray_file) if m3_gray_file.exists() else None

        m3c1, m3c2, m3c3 = st.columns([1.7, 1.2, 1.3])
        m3_mode_label = m3c1.selectbox(
            "Skema Pemetaan Fasa (`m3phase`)",
            options=[
                "2-Phase NIST Standard (1 = Matrix, 2 = Pore)",
                "2-Phase Inverted (1 = Pore, 2 = Matrix)",
                "3-Phase Morphological Rim / Cement (1 = Matrix, 2 = Rim, 3 = Pore)",
                "3-Phase Multi-Otsu Grayscale (1 = Matrix, 2 = Rim/Transition, 3 = Pore)",
                "3-Phase Octave ms3phase.m BMP (0→1 Matrix, 255→2 Pore, 127/128→3 Fluid2)",
            ],
        )
        mode_map = {
            "2-Phase NIST Standard (1 = Matrix, 2 = Pore)": "2phase_matrix1_pore2",
            "2-Phase Inverted (1 = Pore, 2 = Matrix)": "2phase_pore1_matrix2",
            "3-Phase Morphological Rim / Cement (1 = Matrix, 2 = Rim, 3 = Pore)": "3phase_morph_rim",
            "3-Phase Multi-Otsu Grayscale (1 = Matrix, 2 = Rim/Transition, 3 = Pore)": "3phase_multi_otsu",
            "3-Phase Octave ms3phase.m BMP (0→1 Matrix, 255→2 Pore, 127/128→3 Fluid2)": "3phase_octave_ms3phase",
        }
        m3_mode = mode_map[m3_mode_label]

        rim_vox = 1
        custom_t12: tuple[int, int] | None = None
        if m3_mode == "3phase_morph_rim":
            rim_vox = int(m3c2.slider("Tebal Rim / Semen (voxel)", 1, 5, 1))
        elif m3_mode == "3phase_multi_otsu":
            if m3_gray is None:
                m3c2.warning("Sub-sampel ini tidak memiliki `gray_sub.npy`. Gunakan mode Morphological Rim.")
            else:
                auto_t1, auto_t2 = eng.compute_multi_otsu_thresholds(m3_gray, classes=3)
                t_range = m3c2.slider(
                    "Ambang Multi-Otsu (T1, T2)",
                    min_value=1,
                    max_value=254,
                    value=(int(auto_t1), int(auto_t2)),
                )
                custom_t12 = (int(t_range[0]), int(t_range[1]))

        m3_fmt_label = m3c3.selectbox(
            "Format Ekspor File Angka",
            options=[
                "Fortran 1-Kolom (F-order: i→j→k)",
                "4-Kolom Koordinat (i j k phase)",
                "Keduanya (1-Kolom + 4-Kolom + .vti)",
            ],
        )

        can_preview_m3 = not (m3_mode == "3phase_multi_otsu" and m3_gray is None)
        if can_preview_m3:
            phase_zyx, m3_stats = eng.build_m3phase_volume(
                pore_mask=m3_mask,
                mode=m3_mode,
                gray_vol=m3_gray,
                rim_voxels=rim_vox,
                pore_is_dark=pore_is_zero,
                custom_thresholds=custom_t12,
            )
            p_cols = st.columns(m3_stats["nphase"] + 1)
            p_cols[0].metric("Jumlah Fasa (`nphase`)", f"{m3_stats['nphase']}")
            for p_id in range(1, m3_stats["nphase"] + 1):
                p_cols[p_id].metric(
                    f"Phase {p_id}: {m3_stats['legend'][p_id]}",
                    f"{m3_stats['fractions_pct'][p_id]:.2f} %",
                    f"{m3_stats['counts'][p_id]:,} vox",
                )

            # Compact 2D phase map preview
            mid_z = phase_zyx.shape[0] // 2
            fig_m3, ax_m3 = plt.subplots(1, 1, figsize=(4.6, 3.4), dpi=130)
            style_dark_axes(fig_m3, [ax_m3])
            im_handle = ax_m3.imshow(phase_zyx[mid_z], cmap="viridis", vmin=1, vmax=m3_stats["nphase"])
            ax_m3.set_title(
                f"Preview Peta Fasa `{sub_name}` (Z-mid={mid_z}, nphase={m3_stats['nphase']})",
                fontsize=9.5,
            )
            ax_m3.axis("off")
            cbar = fig_m3.colorbar(im_handle, ax=ax_m3, ticks=list(range(1, m3_stats["nphase"] + 1)), fraction=0.046)
            cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
            plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#f8fafc")
            fig_m3.tight_layout()

            prev_col1, prev_col2 = st.columns([1.2, 1.5])
            with prev_col1:
                st.pyplot(fig_m3, use_container_width=True)
            plt.close(fig_m3)

            with prev_col2:
                set_as_solver_input = st.checkbox(
                    f"Jadikan sebagai file input aktif solver Fortran (`Data_{sub_name}.txt`, nphase={m3_stats['nphase']})",
                    value=(m3_mode in ("2phase_matrix1_pore2", "3phase_morph_rim", "3phase_multi_otsu")),
                    help="Memperbarui Data_<sub_name>.txt & nphase agar Tab 3 (amodel.f / Garboczi elas3d_mpi.f) langsung memakai struktur fasa ini.",
                )
                out_1col = m3_target_dir / f"{sub_name}_m3phase_1col.txt"
                out_4col = m3_target_dir / f"{sub_name}_m3phase_4col_ijk.txt"

                if st.button(
                    f"🚀 Konversi & Ekspor File `m3phase` untuk `{sub_name}`",
                    type="primary",
                    use_container_width=True,
                ):
                    exported_files: list[str] = []
                    with circular_loading_popup(
                        f"Mengekspor Konversi m3phase ({m3_stats['nphase']}-Fasa)",
                        f"Menulis array fasa Fortran F-order untuk `{sub_name}`...",
                    ):
                        np.save(m3_target_dir / "phase_vol.npy", phase_zyx)
                        pv_dir = m3_target_dir / "paraview"
                        pv_dir.mkdir(exist_ok=True)
                        vti_p = eng.write_vti(
                            phase_zyx,
                            pv_dir / f"{sub_name}_m3phase.vti",
                            voxel_um=active_vox,
                            array_name="m3phase_id",
                        )
                        exported_files.append(str(vti_p.name))

                        if "1-Kolom" in m3_fmt_label or "Keduanya" in m3_fmt_label:
                            eng.export_m3phase_txt(phase_zyx, out_1col, fmt="1col_fortran")
                            exported_files.append(out_1col.name)
                        if "4-Kolom" in m3_fmt_label or "Keduanya" in m3_fmt_label:
                            eng.export_m3phase_txt(phase_zyx, out_4col, fmt="4col_ijk")
                            exported_files.append(out_4col.name)

                        if set_as_solver_input:
                            solver_txt = m3_target_dir / f"Data_{sub_name}.txt"
                            if out_1col.exists():
                                shutil.copy2(out_1col, solver_txt)
                            else:
                                eng.export_m3phase_txt(phase_zyx, solver_txt, fmt="1col_fortran")
                            exported_files.append(solver_txt.name)
                            save_summary(
                                sub_name,
                                {
                                    "nphase": m3_stats["nphase"],
                                    "m3phase_mode": m3_mode,
                                    "m3phase_fractions_pct": m3_stats["fractions_pct"],
                                },
                            )

                    trigger_completion_alarm(
                        f"Ekspor m3phase `{sub_name}` Selesai",
                        f"Mode {m3_stats['nphase']}-Fasa tersimpan: {', '.join(exported_files)}.",
                    )
                    st.rerun()


# ===========================================================================
# TAB 2: Material Analysis (Porosity, Percolation, PSD & GSD)
# ===========================================================================
with tab2:
    st.subheader(f"2. Analisis Sifat Material Batuan — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    mask_path = sdir / "pore_mask.npy"

    if not mask_path.exists():
        st.info(f"Sub-sampel `{sub_name}` belum diekstrak. Silakan jalankan **Tab 1** terlebih dahulu.")
    else:
        render_pore_variation_widget("tab2_material", sub_name)

        sub_nx_m, sub_ny_m, sub_nz_m, sub_vox_m, _ = get_sub_dimensions(sub_name)
        st.caption(
            f"Grid Aktif: **{sub_nx_m} × {sub_ny_m} × {sub_nz_m}** voxel | Resolusi: **{sub_vox_m} µm/voxel**"
        )

        if st.button(
            f"🔬 Jalankan Analisis Porositas, Perkolasi 3-Sumbu, PSD & GSD (`{sub_name}`)",
            type="primary",
            use_container_width=True,
        ):
            with circular_loading_popup(
                f"Analisis Material 3D — `{sub_name}`",
                "Menghitung porositas total/efektif/terisolasi, 3D Euclidean Distance Transform, serta watershed PSD & GSD...",
            ):
                pore_mask = np.load(mask_path)
                mat = eng.analyze_material(pore_mask, voxel_um=sub_vox_m)
                np.save(sdir / "pore_labels.npy", mat["pore_labels"])
                np.save(sdir / "pore_edt.npy", mat["pore_edt"])
                eng.write_vti(
                    mat["pore_edt"] * sub_vox_m,
                    sdir / "paraview" / f"{sub_name}_pore_radius_map.vti",
                    voxel_um=sub_vox_m,
                    array_name="pore_radius_um",
                )

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
                style_dark_axes(fig, [ax1, ax2])
                if len(mat["pore_diams_um"]):
                    ax1.hist(mat["pore_diams_um"], bins=30, color="#facc15", edgecolor="#0b0f19", alpha=0.9)
                ax1.set_title(
                    f"Pore Size Distribution ({sub_name})\nMean = {mat['psd_mean_um']} µm | Median = {mat['psd_median_um']} µm"
                )
                ax1.set_xlabel("Equivalent Pore Diameter (µm)")
                ax1.set_ylabel("Pore Count")

                if len(mat["grain_diams_um"]):
                    ax2.hist(mat["grain_diams_um"], bins=30, color="#38bdf8", edgecolor="#0b0f19", alpha=0.9)
                ax2.set_title(
                    f"Grain Size Distribution ({sub_name})\nMean = {mat['gsd_mean_um']} µm | Median = {mat['gsd_median_um']} µm"
                )
                ax2.set_xlabel("Equivalent Grain Diameter (µm)")
                ax2.set_ylabel("Grain Count")
                fig.tight_layout()
                fig.savefig(sdir / f"{sub_name}_poin3_psd_gsd.png", dpi=180, facecolor=fig.get_facecolor())
                plt.close(fig)

                pd.DataFrame({"pore_diameter_um": mat["pore_diams_um"]}).to_csv(
                    sdir / f"{sub_name}_psd.csv", index=False
                )
                pd.DataFrame({"grain_diameter_um": mat["grain_diams_um"]}).to_csv(
                    sdir / f"{sub_name}_gsd.csv", index=False
                )

                scalar_keys = [
                    "porosity_total_pct",
                    "porosity_eff_pct",
                    "porosity_iso_pct",
                    "porosity_perc_x_pct",
                    "porosity_perc_y_pct",
                    "porosity_perc_z_pct",
                    "n_pores",
                    "psd_mean_um",
                    "psd_median_um",
                    "psd_max_um",
                    "n_grains",
                    "gsd_mean_um",
                    "gsd_median_um",
                    "gsd_max_um",
                ]
                save_summary(sub_name, {k: mat[k] for k in scalar_keys})

            trigger_completion_alarm(
                f"Analisis Material `{sub_name}` Selesai",
                f"φ_total = {mat['porosity_total_pct']}%, φ_eff = {mat['porosity_eff_pct']}%, "
                f"Mean PSD = {mat['psd_mean_um']} µm, Mean GSD = {mat['gsd_mean_um']} µm.",
            )

        summ = load_summary(sub_name)
        if "porosity_total_pct" in summ:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Porositas Total", f"{summ['porosity_total_pct']} %")
            c2.metric("Porositas Efektif", f"{summ['porosity_eff_pct']} %")
            c3.metric("Porositas Terisolasi", f"{summ.get('porosity_iso_pct', 0.0)} %")
            c4.metric("Mean Pore Diam (PSD)", f"{summ['psd_mean_um']} µm")
            c5.metric("Mean Grain Diam (GSD)", f"{summ['gsd_mean_um']} µm")

            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Perkolasi Sumbu-X", f"{summ.get('porosity_perc_x_pct', 0.0)} %")
            pc2.metric("Perkolasi Sumbu-Y", f"{summ.get('porosity_perc_y_pct', 0.0)} %")
            pc3.metric("Perkolasi Sumbu-Z", f"{summ.get('porosity_perc_z_pct', 0.0)} %")

            img_p = sdir / f"{sub_name}_poin3_psd_gsd.png"
            if img_p.exists():
                st.image(str(img_p), use_container_width=True)


# ===========================================================================
# TAB 3: Physics Simulations & Auto-Edit Fortran / Palabos
# ===========================================================================
with tab3:
    st.subheader(f"3. Simulasi Fisika Batuan & Auto-Edit Solver — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    summ = load_summary(sub_name)
    nx_s, ny_s, nz_s, sub_vox_s, saved_nphase = get_sub_dimensions(sub_name)
    phi_frac = (summ.get("porosity_total_pct") or summ.get("porosity_binary_pct") or 18.0) / 100.0
    data_txt = sdir / f"Data_{sub_name}.txt"
    pal_dat = sdir / f"{sub_name}_palabos.dat"

    if not data_txt.exists():
        st.info(f"File `{data_txt.name}` belum tersedia. Silakan ekstrak sub-sampel di **Tab 1** terlebih dahulu.")
    else:
        st.markdown(
            f'<div class="drp-infobox">'
            f"<b>Sub-Sampel Aktif:</b> <code>{sub_name}</code> &nbsp;|&nbsp; "
            f"<b>Dimensi Grid Aktual:</b> <code>nx={nx_s}, ny={ny_s}, nz={nz_s}</code> "
            f"({nx_s * ny_s * nz_s:,} elemen) &nbsp;|&nbsp; "
            f"<b>File Fasa Aktif:</b> <code>{data_txt.name}</code> (<code>nphase={saved_nphase}</code>) &nbsp;|&nbsp; "
            f"<b>Porositas Referensi:</b> <code>{phi_frac * 100:.2f}%</code>"
            f"</div>",
            unsafe_allow_html=True,
        )

        sim_tab1, sim_tab2, sim_tab3 = st.tabs([
            "⚡ Resistivity FEM (amodel.f)",
            "🪨 Garboczi Elasticity MPI (elas3d_mpi.f)",
            "🌊 LBM Permeability (Palabos 3D)",
        ])

        # --- Sub-Tab 1: Electrical Resistivity (amodel.f) ---
        with sim_tab1:
            render_pore_variation_widget("tab3_resistivity", sub_name)

            rc_mode = st.radio(
                "Mode Jumlah Fasa Listrik (`amodel.f`)",
                options=[2, 3],
                index=1 if saved_nphase == 3 else 0,
                format_func=lambda x: f"{x}-Phase Microstructure (nphase={x})",
                horizontal=True,
            )
            if rc_mode == 2:
                c1, c2, c3, c4 = st.columns(4)
                sig_p1 = c1.number_input("σ Phase 1 — Matriks (S/m)", value=0.0, format="%.6f")
                sig_p2 = c2.number_input("σ Phase 2 — Brine Pori (S/m)", value=1.0, format="%.4f")
                sig_p3 = 0.0
                e_kmax = c3.number_input("kmax (amodel)", min_value=5, max_value=300, value=40)
                e_ldemb = c4.number_input("ldemb (amodel)", min_value=10, max_value=300, value=50)
                ref_brine_sigma = sig_p2
            else:
                c1, c2, c3, c4, c5 = st.columns(5)
                sig_p1 = c1.number_input("σ Phase 1 — Matriks (S/m)", value=0.0, format="%.6f")
                sig_p2 = c2.number_input("σ Phase 2 — Clay Rim (S/m)", value=0.05, format="%.4f")
                sig_p3 = c3.number_input("σ Phase 3 — Brine Pori (S/m)", value=1.0, format="%.4f")
                e_kmax = c4.number_input("kmax (amodel)", min_value=5, max_value=300, value=40)
                e_ldemb = c5.number_input("ldemb (amodel)", min_value=10, max_value=300, value=50)
                ref_brine_sigma = sig_p3

            ec1, ec2, ec3 = st.columns(3)
            ex = ec1.number_input("Applied Field Ex", value=1.0)
            ey = ec2.number_input("Applied Field Ey", value=1.0)
            ez = ec3.number_input("Applied Field Ez", value=1.0)

            run_dir = sdir / "electricity"
            if st.button("⚡ Auto-Edit amodel.f, Compile & Run", type="primary", use_container_width=True):
                if not amodel_tpl.exists():
                    st.error(f"Template `{amodel_tpl}` tidak ditemukan. Sesuaikan path di sidebar.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    with circular_loading_popup(
                        f"Menjalankan Solver Resistivitas FEM (`amodel.f`)",
                        f"Auto-patching grid {nx_s}×{ny_s}×{nz_s} (nphase={rc_mode}), kompilasi gfortran -O2, dan relaksasi gradien konjugat...",
                    ):
                        # Ensure input phase file matches requested nphase
                        target_in_name = data_txt.name
                        if rc_mode == 3 and saved_nphase < 3:
                            base_m = np.load(sdir / "pore_mask.npy")
                            ph3, _ = eng.build_m3phase_volume(base_m, mode="3phase_morph_rim", rim_voxels=1)
                            target_in_name = f"Data_{sub_name}_3phase.txt"
                            eng.export_m3phase_txt(ph3, run_dir / target_in_name, fmt="1col_fortran")
                        elif rc_mode == 2 and saved_nphase > 2:
                            base_m = np.load(sdir / "pore_mask.npy")
                            target_in_name = f"Data_{sub_name}_2phase.txt"
                            eng.write_fortran_data_txt(base_m, run_dir / target_in_name)
                        else:
                            shutil.copy2(data_txt, run_dir / target_in_name)

                        _, changes = eng.patch_amodel_fortran(
                            amodel_tpl,
                            run_dir / "amodel.f",
                            nx=nx_s,
                            ny=ny_s,
                            nz=nz_s,
                            input_file=target_in_name,
                            output_file="a.output.dat",
                            sigma_solid=sig_p1,
                            sigma_pore=sig_p2,
                            nphase=rc_mode,
                            sigma_phase3=sig_p3,
                            ex=ex,
                            ey=ey,
                            ez=ez,
                            kmax=int(e_kmax),
                            ldemb=int(e_ldemb),
                        )
                        rc1, out1 = eng.run_cmd(["gfortran", "-O2", "amodel.f", "-o", "amodel.exe"], run_dir)
                        rc2, out2 = (0, "")
                        parsed_res: dict[str, Any] = {}
                        if rc1 == 0:
                            rc2, out2 = eng.run_cmd(["./amodel.exe"], run_dir)
                            if (run_dir / "a.output.dat").exists():
                                parsed_res = eng.parse_amodel_output(
                                    run_dir / "a.output.dat",
                                    sigma_pore=ref_brine_sigma,
                                    porosity=phi_frac,
                                )
                                save_summary(sub_name, parsed_res)

                    with st.expander("🔍 Audit Baris `amodel.f` yang Otomatis Diubah", expanded=False):
                        st.markdown("\n".join(f"- {c}" for c in changes))

                    if rc1 != 0:
                        st.error("Kompilasi `gfortran` gagal:")
                        st.code(out1)
                    else:
                        st.code(out2[-2000:] if out2 else "Selesai (hasil ditulis ke a.output.dat)")
                        trigger_completion_alarm(
                            f"Simulasi Resistivitas `{sub_name}` Selesai",
                            f"σ_eff = {parsed_res.get('sigma_eff_S_m')} S/m | "
                            f"F = {parsed_res.get('formation_factor_F')} | m = {parsed_res.get('cementation_m')}",
                        )

            summ_r = load_summary(sub_name)
            if "sigma_eff_S_m" in summ_r:
                rm1, rm2, rm3, rm4 = st.columns(4)
                rm1.metric("σ Efektif", f"{summ_r.get('sigma_eff_S_m')} S/m")
                rm2.metric("ρ Efektif", f"{summ_r.get('rho_eff_Ohm_m')} Ω·m")
                rm3.metric("Formation Factor (F)", f"{summ_r.get('formation_factor_F')}")
                rm4.metric("Eksponen Sementasi (m)", f"{summ_r.get('cementation_m')}")

        # --- Sub-Tab 2: Garboczi Elasticity MPI (elas3d_mpi.f) ---
        with sim_tab2:
            render_pore_variation_widget("tab3_elasticity", sub_name)

            preset_names = list(eng.GARBOCZI_PRESETS.keys()) + ["Custom Manual Moduli"]
            default_preset_idx = 3 if saved_nphase == 3 else 0
            selected_preset = st.selectbox(
                "Preset Fisika Batuan Garboczi (`elas3d_mpi.f`)",
                options=preset_names,
                index=default_preset_idx,
            )

            if selected_preset != "Custom Manual Moduli":
                p_info = eng.GARBOCZI_PRESETS[selected_preset]
                st.caption(f"📘 {p_info['description']}")
                el_nphase = int(p_info["nphase"])
                default_phases = p_info["phases"]
            else:
                el_nphase = int(
                    st.radio(
                        "Jumlah Fasa Elastisitas (`nphase`)",
                        options=[2, 3],
                        index=1 if saved_nphase == 3 else 0,
                        horizontal=True,
                    )
                )
                default_phases = [
                    {"name": "Phase 1 (Matrix)", "K_GPa": 37.0, "G_GPa": 44.0, "rho_kgm3": 2650.0},
                    {"name": "Phase 2 (Rim / Fluid)", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
                    {"name": "Phase 3 (Pore Fluid)", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
                ][:el_nphase]

            phase_moduli_inputs: list[tuple[float, float]] = []
            phase_densities_inputs: list[float] = []

            for idx_p in range(el_nphase):
                dp = default_phases[idx_p]
                pc1, pc2, pc3 = st.columns(3)
                k_val = float(
                    pc1.number_input(
                        f"K — {dp['name']} (GPa)",
                        min_value=0.0,
                        max_value=500.0,
                        value=float(dp["K_GPa"]),
                        step=0.5,
                        key=f"garb_k_{selected_preset}_{el_nphase}_{idx_p}",
                    )
                )
                g_val = float(
                    pc2.number_input(
                        f"G — {dp['name']} (GPa)",
                        min_value=0.0,
                        max_value=500.0,
                        value=float(dp["G_GPa"]),
                        step=0.5,
                        key=f"garb_g_{selected_preset}_{el_nphase}_{idx_p}",
                    )
                )
                rho_val = float(
                    pc3.number_input(
                        f"ρ — {dp['name']} (kg/m³)",
                        min_value=0.0,
                        max_value=8000.0,
                        value=float(dp["rho_kgm3"]),
                        step=10.0,
                        key=f"garb_rho_{selected_preset}_{el_nphase}_{idx_p}",
                    )
                )
                phase_moduli_inputs.append((k_val, g_val))
                phase_densities_inputs.append(rho_val)

            ec1, ec2, ec3 = st.columns([1.0, 1.0, 1.4])
            el_kmax = int(ec1.number_input("kmax (elas3d)", min_value=5, max_value=200, value=20))
            el_ldemb = int(ec2.number_input("ldemb (elas3d)", min_value=10, max_value=300, value=50))
            rim_auto_vox = 1
            if el_nphase == 3 and saved_nphase < 3:
                rim_auto_vox = int(
                    ec3.number_input(
                        "Auto 3-Phase Rim Thickness (voxel)",
                        min_value=1,
                        max_value=5,
                        value=1,
                        help="Karena Data.txt aktif masih 2-fasa, studio otomatis membuat file input 3-fasa (1=Matrix, 2=Clay Rim, 3=Pore).",
                    )
                )

            run_dir = sdir / "elasticity"
            if st.button(
                f"🪨 Auto-Edit Garboczi elas3d_mpi.f ({nx_s}×{ny_s}×{nz_s}, {el_nphase}-Phase), Compile MPI & Run",
                type="primary",
                use_container_width=True,
            ):
                if not elas_tpl.exists():
                    st.error(f"Template `{elas_tpl}` tidak ditemukan. Sesuaikan path di sidebar.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    eff_cores = min(int(n_cores), max(1, nz_s // 2))
                    with circular_loading_popup(
                        f"Menjalankan Garboczi Elasticity MPI (`elas3d_mpi.f`)",
                        f"Grid {nx_s}×{ny_s}×{nz_s} | {el_nphase}-Phase ({selected_preset}) | mpifort & mpirun -np {eff_cores}...",
                    ):
                        target_in_name = data_txt.name
                        if el_nphase == 3 and saved_nphase < 3:
                            base_m = np.load(sdir / "pore_mask.npy")
                            ph3, _ = eng.build_m3phase_volume(
                                base_m, mode="3phase_morph_rim", rim_voxels=rim_auto_vox
                            )
                            target_in_name = f"Data_{sub_name}_3phase.txt"
                            eng.export_m3phase_txt(ph3, run_dir / target_in_name, fmt="1col_fortran")
                        elif el_nphase == 2 and saved_nphase > 2:
                            base_m = np.load(sdir / "pore_mask.npy")
                            target_in_name = f"Data_{sub_name}_2phase.txt"
                            eng.write_fortran_data_txt(base_m, run_dir / target_in_name)
                        else:
                            shutil.copy2(data_txt, run_dir / target_in_name)

                        _, changes = eng.patch_elas3d_fortran(
                            elas_tpl,
                            run_dir / "elas3d_mpi.f",
                            nx=nx_s,
                            ny=ny_s,
                            nz=nz_s,
                            input_file=target_in_name,
                            output_file="elas_output.out",
                            nphase=el_nphase,
                            phase_moduli=phase_moduli_inputs,
                            kmax=el_kmax,
                            ldemb=el_ldemb,
                        )
                        rc1, out1 = eng.run_cmd(
                            ["mpifort", "-O2", "-fallow-argument-mismatch", "elas3d_mpi.f", "-o", "elas3d.exe"],
                            run_dir,
                        )
                        rc2, out2 = (0, "")
                        parsed_el: dict[str, Any] = {}
                        if rc1 == 0:
                            if (run_dir / "elas_output.out").exists():
                                (run_dir / "elas_output.out").unlink()
                            rc2, out2 = eng.run_cmd(
                                ["mpirun", "--oversubscribe", "-np", str(eff_cores), "./elas3d.exe"],
                                run_dir,
                            )
                            if (run_dir / "elas_output.out").exists():
                                parsed_el = eng.parse_elas3d_output(
                                    run_dir / "elas_output.out",
                                    porosity=phi_frac,
                                    rho_solid_kgm3=phase_densities_inputs[0],
                                    rho_fluid_kgm3=phase_densities_inputs[-1],
                                    phase_densities_kgm3=phase_densities_inputs,
                                )
                                parsed_el["elas_preset"] = selected_preset
                                parsed_el["elas_nphase"] = el_nphase
                                save_summary(sub_name, parsed_el)

                    with st.expander("🔍 Audit Baris `elas3d_mpi.f` yang Otomatis Diubah", expanded=False):
                        st.markdown("\n".join(f"- {c}" for c in changes))

                    if rc1 != 0:
                        st.error("Kompilasi `mpifort` gagal:")
                        st.code(out1)
                    else:
                        st.code(out2[-2500:] if out2 else "Selesai (lihat elas_output.out)")
                        if parsed_el.get("K_GPa") is not None:
                            trigger_completion_alarm(
                                f"Simulasi Elastisitas Garboczi `{sub_name}` Selesai",
                                f"K = {parsed_el.get('K_GPa')} GPa, G = {parsed_el.get('G_GPa')} GPa | "
                                f"Vp = {parsed_el.get('Vp_m_s')} m/s, Vs = {parsed_el.get('Vs_m_s')} m/s.",
                            )
                        else:
                            st.warning("Solver selesai namun modulus belum ter-parse. Periksa log MPI di atas.")

            summ_e = load_summary(sub_name)
            if summ_e.get("K_GPa") is not None:
                em1, em2, em3, em4, em5, em6 = st.columns(6)
                em1.metric("Bulk (K)", f"{summ_e.get('K_GPa')} GPa")
                em2.metric("Shear (G)", f"{summ_e.get('G_GPa')} GPa")
                em3.metric("Young (E)", f"{summ_e.get('E_GPa')} GPa")
                em4.metric("Poisson (ν)", f"{summ_e.get('nu')}")
                em5.metric("Vp", f"{summ_e.get('Vp_m_s')} m/s")
                em6.metric("Vs", f"{summ_e.get('Vs_m_s')} m/s")

        # --- Sub-Tab 3: LBM Permeability (Palabos 3D) ---
        with sim_tab3:
            render_pore_variation_widget("tab3_permeability", sub_name)

            delta_p = st.number_input("Gradien Tekanan Lattice (Delta P Palabos)", value=0.00005, format="%.6f")
            run_dir = sdir / "permeability"
            if st.button(
                f"🌊 Jalankan Palabos 3D Permeability ({nx_s}×{ny_s}×{nz_s}) & Ekspor Velocity .vti",
                type="primary",
                use_container_width=True,
            ):
                if not palabos_bin.exists():
                    st.error(f"Binary Palabos tidak ditemukan di `{palabos_bin}`.")
                else:
                    run_dir.mkdir(exist_ok=True)
                    tmp_dir = run_dir / "tmp"
                    tmp_dir.mkdir(exist_ok=True)
                    if not pal_dat.exists():
                        eng.write_palabos_dat(np.load(sdir / "pore_mask.npy"), pal_dat)
                    shutil.copy2(pal_dat, run_dir / pal_dat.name)
                    cmd = [
                        "mpirun",
                        "--oversubscribe",
                        "-np",
                        str(n_cores),
                        str(palabos_bin),
                        pal_dat.name,
                        "tmp/",
                        str(nx_s),
                        str(ny_s),
                        str(nz_s),
                        f"{delta_p:.8f}",
                    ]
                    with circular_loading_popup(
                        f"Menjalankan Lattice Boltzmann 3D (Palabos)",
                        f"Simulasi aliran D3Q19 pada domain {nx_s}×{ny_s}×{nz_s} dengan {n_cores} core MPI...",
                    ):
                        _, out = eng.run_cmd(cmd, run_dir)
                        (run_dir / "palabos_log.txt").write_text(out, encoding="utf-8")
                        parsed_p = eng.parse_palabos_log(out, voxel_um=sub_vox_s)
                        save_summary(sub_name, parsed_p)

                        pv_dir = sdir / "paraview"
                        pv_dir.mkdir(exist_ok=True)
                        copied = []
                        for vti in tmp_dir.glob("*.vti"):
                            dst = pv_dir / f"{sub_name}_{vti.name}"
                            shutil.copy2(vti, dst)
                            copied.append(dst.name)

                    st.code(out[-2500:] if out else "Palabos selesai.")
                    trigger_completion_alarm(
                        f"Simulasi Permeabilitas Palabos `{sub_name}` Selesai",
                        f"Permeabilitas k = {parsed_p.get('k_mD')} mD ({parsed_p.get('k_LB_lu2')} lu²). "
                        f"File ParaView disalin: {len(copied)} file.",
                    )

            summ_p = load_summary(sub_name)
            if summ_p.get("k_mD") is not None:
                pm1, pm2, pm3 = st.columns(3)
                pm1.metric("Permeabilitas Absolut (k)", f"{summ_p.get('k_mD')} mD")
                pm2.metric("Permeabilitas (Darcy)", f"{summ_p.get('k_Darcy', round(summ_p['k_mD']/1000.0, 6))} D")
                pm3.metric("Lattice Permeability", f"{summ_p.get('k_LB_lu2')} lu²")


# ===========================================================================
# TAB 4: Pore Network Model (PNM) & ParaView .vtk Export
# ===========================================================================
with tab4:
    st.subheader(f"4. Pore Network Modeling (PNM) & Ekspor VTK — `{sub_name}`")
    sdir = get_sub_dir(sub_name)
    mask_path = sdir / "pore_mask.npy"

    if not mask_path.exists():
        st.info(f"Sub-sampel `{sub_name}` belum diekstrak. Silakan jalankan **Tab 1** terlebih dahulu.")
    else:
        render_pore_variation_widget("tab4_pnm", sub_name)
        _, _, _, sub_vox_pnm, _ = get_sub_dimensions(sub_name)

        if st.button(
            f"🕸️ Ekstrak Pore Network Model & Export `.vtk` ParaView (`{sub_name}`)",
            type="primary",
            use_container_width=True,
        ):
            with circular_loading_popup(
                f"Mengekstrak Pore Network Model — `{sub_name}`",
                "Mengidentifikasi pore bodies, saluran throat, coordination number (Z), tortuositas, dan menulis PolyData .vtk...",
            ):
                pore_mask = np.load(mask_path)
                pl = np.load(sdir / "pore_labels.npy") if (sdir / "pore_labels.npy").exists() else None
                pe = np.load(sdir / "pore_edt.npy") if (sdir / "pore_edt.npy").exists() else None
                pnm = eng.extract_pnm(pore_mask, voxel_um=sub_vox_pnm, pore_labels=pl, pore_edt=pe)

                pv_dir = sdir / "paraview"
                pv_dir.mkdir(exist_ok=True)
                vtk_path = eng.write_pnm_vtk(
                    pnm["pore_coords_um"],
                    pnm["pore_radii_um"],
                    pnm["pore_coord_num"],
                    pnm["throat_conns"],
                    pnm["throat_radii_um"],
                    pv_dir / f"{sub_name}_pnm_network.vtk",
                )

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=180)
                style_dark_axes(fig, [ax1, ax2])
                if len(pnm["pore_coord_num"]):
                    ax1.hist(
                        pnm["pore_coord_num"],
                        bins=range(0, int(pnm["max_coord_num"]) + 2),
                        color="#facc15",
                        edgecolor="#0b0f19",
                        align="left",
                    )
                ax1.set_title(f"Coordination Number ({sub_name})\nMean Z = {pnm['mean_coord_num']}")
                ax1.set_xlabel("Coordination Number (Z)")
                ax1.set_ylabel("Pore Count")

                if len(pnm["throat_radii_um"]):
                    ax2.hist(pnm["throat_radii_um"], bins=25, color="#10b981", edgecolor="#0b0f19")
                ax2.set_title(
                    f"Throat Radius Distribution ({sub_name})\nMean r_t = {pnm['mean_throat_radius_um']} µm"
                )
                ax2.set_xlabel("Throat Radius (µm)")
                ax2.set_ylabel("Throat Count")
                fig.tight_layout()
                fig.savefig(sdir / f"{sub_name}_poin5_pnm.png", dpi=180, facecolor=fig.get_facecolor())
                plt.close(fig)

                save_summary(
                    sub_name,
                    {
                        "pnm_n_pores": pnm["n_pores"],
                        "pnm_n_throats": pnm["n_throats"],
                        "pnm_mean_coord_num": pnm["mean_coord_num"],
                        "pnm_mean_pore_radius_um": pnm["mean_pore_radius_um"],
                        "pnm_mean_throat_radius_um": pnm["mean_throat_radius_um"],
                        "pnm_tortuosity_est": pnm["tortuosity_est"],
                    },
                )

            trigger_completion_alarm(
                f"Ekstraksi PNM `{sub_name}` Selesai",
                f"Pores = {pnm['n_pores']}, Throats = {pnm['n_throats']}, Mean Z = {pnm['mean_coord_num']} | "
                f"File VTK: `{vtk_path.name}`.",
            )

        summ_pnm = load_summary(sub_name)
        if "pnm_n_pores" in summ_pnm:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Jumlah Pori (Bodies)", summ_pnm["pnm_n_pores"])
            c2.metric("Jumlah Saluran (Throats)", summ_pnm["pnm_n_throats"])
            c3.metric("Mean Coordination (Z)", summ_pnm["pnm_mean_coord_num"])
            c4.metric("Tortuositas Geometrik", summ_pnm["pnm_tortuosity_est"])

            img_p = sdir / f"{sub_name}_poin5_pnm.png"
            if img_p.exists():
                st.image(str(img_p), use_container_width=True)
            st.markdown(
                '<div class="drp-infobox">'
                "<b>Tips Visualisasi 3D PNM di ParaView:</b> Buka file <code>*_pnm_network.vtk</code> → klik <b>Apply</b> → "
                "tambahkan filter <b>Glyph</b> (Glyph Type: <i>Sphere</i>, Scale Array: <code>pore_radius_um</code>) untuk bola pori, "
                "dan tambahkan filter <b>Tube</b> (Vary Radius: <i>By Scalar</i>, Scalars: <code>throat_radius_um</code>) untuk leher pori."
                "</div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 5: Multi-Sample & Variation Summary + Universal ParaView .vti Converter
# ===========================================================================
with tab5:
    st.subheader("5. Rekap Perbandingan Multi-Sampel & Variasi Struktur Pori")
    rows: list[dict[str, Any]] = []
    for p in sorted(work_root.iterdir(), key=eng.natural_sort_key):
        if p.is_dir() and (p / "summary.json").exists():
            try:
                rows.append(json.loads((p / "summary.json").read_text(encoding="utf-8")))
            except Exception:
                pass

    if rows:
        df = pd.DataFrame(rows)
        preferred_cols = [
            "sub_name",
            "parent_sample",
            "variation_type",
            "nx",
            "ny",
            "nz",
            "nphase",
            "voxel_um",
            "porosity_binary_pct",
            "porosity_total_pct",
            "porosity_eff_pct",
            "porosity_delta_pct",
            "psd_mean_um",
            "gsd_mean_um",
            "sigma_eff_S_m",
            "formation_factor_F",
            "cementation_m",
            "K_GPa",
            "G_GPa",
            "E_GPa",
            "nu",
            "Vp_m_s",
            "Vs_m_s",
            "k_mD",
            "pnm_n_pores",
            "pnm_n_throats",
            "pnm_mean_coord_num",
            "pnm_tortuosity_est",
        ]
        ordered = [c for c in preferred_cols if c in df.columns] + [
            c for c in df.columns if c not in preferred_cols
        ]
        df = df[ordered]
        st.dataframe(df, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Tabel Rekap Multi-Sampel & Variasi (CSV)",
            data=csv_bytes,
            file_name="Rekap_Geotom_DRP_Studio_v2.csv",
            mime="text/csv",
            type="primary",
        )
    else:
        st.info("Belum ada data sub-sampel yang tersimpan di folder workspace.")

    st.divider()
    st.subheader("📦 Converter Mandiri ke Format ParaView (`.vti`) — Mendukung Kubus & Non-Kubus")
    st.caption(
        "Konversi file `.npy`, `Data*.txt` (1-kolom Fortran F-order), maupun `*_4col_ijk.txt` (`i j k phase`) "
        "menjadi VTK XML ImageData (`.vti`) siap render 3D di ParaView."
    )

    conv_src = st.text_input(
        "Path File Sumber (.npy atau .txt)",
        value=str(get_sub_dir(sub_name) / f"Data_{sub_name}.txt"),
    )
    cc1, cc2, cc3, cc4, cc5 = st.columns(5)
    conv_nx = int(cc1.number_input("nx", min_value=4, max_value=2000, value=int(active_nx)))
    conv_ny = int(cc2.number_input("ny", min_value=4, max_value=2000, value=int(active_ny)))
    conv_nz = int(cc3.number_input("nz", min_value=4, max_value=2000, value=int(active_nz)))
    conv_dx = float(
        cc4.number_input("Voxel Spacing (µm)", min_value=0.05, max_value=200.0, value=float(active_vox))
    )
    conv_out = cc5.text_input("Nama File Output (.vti)", value=f"{sub_name}_converted.vti")

    if st.button("🔄 Convert ke ParaView (.vti)", type="primary", use_container_width=True):
        src_p = Path(conv_src)
        if not src_p.exists():
            st.error(f"File tidak ditemukan: `{src_p}`")
        else:
            try:
                with circular_loading_popup(
                    "Mengonversi Matriks 3D ke ParaView (.vti)",
                    f"Membaca `{src_p.name}` ({conv_nx}×{conv_ny}×{conv_nz}) dan menulis binary XML ImageData...",
                ):
                    vol = eng.load_txt_or_npy_volume(src_p, nx=conv_nx, ny=conv_ny, nz=conv_nz)
                    out_vti = src_p.parent / conv_out
                    eng.write_vti(vol, out_vti, voxel_um=conv_dx, array_name="rock_phase")
                trigger_completion_alarm(
                    "Konversi ParaView (.vti) Selesai",
                    f"File `{out_vti}` ({vol.shape[2]}×{vol.shape[1]}×{vol.shape[0]}) siap dibuka di ParaView.",
                )
            except Exception as exc:
                st.error(f"Gagal mengonversi file: {exc}")


# ---------------------------------------------------------------------------
# Render Active Completion Alarm & Web Audio Loop in Top Slot
# ---------------------------------------------------------------------------
render_alarm_banner(alarm_banner_slot)

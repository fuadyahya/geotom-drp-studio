"""
Geotom DRP Localhost Studio — v3.0 (ElevenLabs-Inspired, Easy-Use Project Workflow)
End-to-end Digital Rock Physics Streamlit Workbench for WSL2.

Run on WSL2:
  ./start_studio.sh
  # or: streamlit run app.py --server.port 8501
Open in browser:
  http://localhost:8501
"""

from __future__ import annotations

import contextlib
import html as _html
import json
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import drp_engine as eng


BASE_DIR = Path(__file__).resolve().parent
APP_ROOT = BASE_DIR
SETTINGS_FILE = BASE_DIR / ".studio_settings.json"

st.set_page_config(
    page_title="Geotom DRP Studio v3.0",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
if "theme" not in st.session_state:
    st.session_state["theme"] = "light"  # ElevenLabs Light Mode default
if "view_mode" not in st.session_state:
    st.session_state["view_mode"] = "home"  # "home" | "workspace" | "settings"
if "active_project_dir" not in st.session_state:
    st.session_state["active_project_dir"] = ""
if "active_step" not in st.session_state:
    st.session_state["active_step"] = 1
if "show_new_project" not in st.session_state:
    st.session_state["show_new_project"] = False
if "alarm_active" not in st.session_state:
    st.session_state["alarm_active"] = False
if "alarm_title" not in st.session_state:
    st.session_state["alarm_title"] = ""
if "alarm_msg" not in st.session_state:
    st.session_state["alarm_msg"] = ""
if "alarm_nonce" not in st.session_state:
    st.session_state["alarm_nonce"] = 0

studio_cfg = eng.load_studio_settings(SETTINGS_FILE, base_dir=BASE_DIR)
projects_root = Path(studio_cfg["projects_root"])
projects_root.mkdir(parents=True, exist_ok=True)
amodel_tpl = Path(studio_cfg["amodel_tpl"]) if studio_cfg.get("amodel_tpl") else (BASE_DIR / "solvers" / "amodel.f")
elas3d_tpl = Path(studio_cfg["elas_tpl"]) if studio_cfg.get("elas_tpl") else (BASE_DIR / "solvers" / "elas3d_mpi.f")
elas_tpl = elas3d_tpl
palabos_bin_str = str(studio_cfg.get("palabos_bin") or "").strip()
palabos_bin: Path | None = Path(palabos_bin_str) if palabos_bin_str else None
n_cores = int(studio_cfg["n_cores"])


# ---------------------------------------------------------------------------
# 1. ElevenLabs-Inspired Theme CSS (Dynamic Light / Dark Mode)
# ---------------------------------------------------------------------------
def inject_theme_css(theme: str) -> None:
    is_dark = theme == "dark"
    vars_block = (
        """
        --bg-canvas: #0B1120;
        --bg-sidebar: #0F172A;
        --bg-card: #151F33;
        --bg-subtle: #1E293B;
        --input-bg: #1E293B;
        --input-border: #334155;
        --input-fg: #F8FAFC;
        --input-placeholder: #94A3B8;
        --menu-bg: #1E293B;
        --menu-hover: #334155;
        --menu-selected: #0F172A;
        --step-btn-bg: #1E293B;
        --step-btn-hover: #334155;
        --code-bg: #1E293B;
        --code-fg: #FACC15;
        --code-border: #334155;
        --border-soft: #1E293B;
        --border-strong: #334155;
        --text-main: #F8FAFC;
        --text-muted: #94A3B8;
        --btn-pri-bg: #FACC15;
        --btn-pri-fg: #0F172A;
        --btn-pri-hover: #FDE047;
        --btn-sec-bg: #1E293B;
        --btn-sec-fg: #F8FAFC;
        --btn-sec-hover: #334155;
        --pill-done-bg: rgba(16, 185, 129, 0.16);
        --pill-done-fg: #34D399;
        --pill-lock-bg: #111827;
        --pill-lock-fg: #64748B;
        --overlay-bg: rgba(11, 17, 32, 0.85);
        --spinner-track: rgba(250, 204, 21, 0.20);
        --spinner-head: #FACC15;
        --shadow-card: 0 6px 22px rgba(0, 0, 0, 0.35);
        """
        if is_dark
        else """
        --bg-canvas: #FFFFFF;
        --bg-sidebar: #FAFAFA;
        --bg-card: #FFFFFF;
        --bg-subtle: #F3F4F6;
        --input-bg: #FFFFFF;
        --input-border: #D1D5DB;
        --input-fg: #111111;
        --input-placeholder: #6B7280;
        --menu-bg: #FFFFFF;
        --menu-hover: #F3F4F6;
        --menu-selected: #E5E7EB;
        --step-btn-bg: #F3F4F6;
        --step-btn-hover: #E5E7EB;
        --code-bg: #F3F4F6;
        --code-fg: #111827;
        --code-border: #E5E7EB;
        --border-soft: #ECECEE;
        --border-strong: #D1D5DB;
        --text-main: #111111;
        --text-muted: #6B7280;
        --btn-pri-bg: #0F0F10;
        --btn-pri-fg: #FFFFFF;
        --btn-pri-hover: #27272A;
        --btn-sec-bg: #FFFFFF;
        --btn-sec-fg: #111111;
        --btn-sec-hover: #F3F4F6;
        --pill-done-bg: #ECFDF5;
        --pill-done-fg: #047857;
        --pill-lock-bg: #F9FAFB;
        --pill-lock-fg: #9CA3AF;
        --overlay-bg: rgba(255, 255, 255, 0.86);
        --spinner-track: #E5E7EB;
        --spinner-head: #0F0F10;
        --shadow-card: 0 2px 10px rgba(15, 15, 16, 0.05);
        """
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {{
            {vars_block}
            color-scheme: {"dark" if is_dark else "light"};
        }}

        html, body, [data-testid="stAppViewContainer"], .stApp {{
            background-color: var(--bg-canvas) !important;
            color: var(--text-main) !important;
            font-family: 'Inter', 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        /* Top Streamlit Header: transparent & high-contrast icons, zero overlap */
        header[data-testid="stHeader"] {{
            background: transparent !important;
            color: var(--text-main) !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg,
        header[data-testid="stHeader"] span {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}

        [data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--border-soft) !important;
        }}
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {{
            color: var(--text-main);
        }}

        /* Safe top padding so breadcrumb & Light/Dark toggle never collide with Deploy toolbar */
        .block-container {{
            padding-top: 3.5rem !important;
            padding-bottom: 3rem !important;
            max-width: 1280px !important;
        }}

        h1, h2, h3, h4 {{
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, sans-serif !important;
            letter-spacing: -0.02em !important;
            color: var(--text-main) !important;
        }}

        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stCheckbox"] label span,
        [data-testid="stRadio"] label span,
        [data-testid="stRadio"] label p {{
            color: var(--text-main) !important;
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: var(--text-muted) !important;
        }}

        /* Inline <code> matching Light / Dark theme cleanly */
        code, pre code, .stMarkdown code {{
            background-color: var(--code-bg) !important;
            color: var(--code-fg) !important;
            border: 1px solid var(--code-border) !important;
            border-radius: 6px !important;
            padding: 0.10rem 0.36rem !important;
            font-size: 0.85em !important;
            font-weight: 500 !important;
        }}

        /* CRITICAL: Explicit High-Contrast Inputs, Textareas, Number Inputs & +/- Step Buttons */
        input, textarea,
        [data-baseweb="input"],
        [data-baseweb="base-input"],
        [data-baseweb="textarea"] {{
            background-color: var(--input-bg) !important;
            color: var(--input-fg) !important;
            -webkit-text-fill-color: var(--input-fg) !important;
            caret-color: var(--input-fg) !important;
        }}

        [data-baseweb="input"],
        [data-baseweb="textarea"],
        [data-baseweb="select"] > div {{
            background-color: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            border-radius: 10px !important;
            color: var(--input-fg) !important;
        }}

        [data-baseweb="input"] input,
        [data-baseweb="base-input"] input,
        [data-baseweb="textarea"] textarea,
        .stTextInput input,
        .stNumberInput input {{
            background-color: var(--input-bg) !important;
            color: var(--input-fg) !important;
            -webkit-text-fill-color: var(--input-fg) !important;
            caret-color: var(--input-fg) !important;
            opacity: 1 !important;
        }}

        input::placeholder,
        textarea::placeholder {{
            color: var(--input-placeholder) !important;
            -webkit-text-fill-color: var(--input-placeholder) !important;
            opacity: 1 !important;
        }}

        /* st.number_input +/- Step Buttons */
        [data-testid="stNumberInputStepDown"],
        [data-testid="stNumberInputStepUp"],
        .stNumberInput button,
        button[aria-label="Step up"],
        button[aria-label="Step down"] {{
            background-color: var(--step-btn-bg) !important;
            color: var(--input-fg) !important;
            border-color: var(--input-border) !important;
        }}
        [data-testid="stNumberInputStepDown"]:hover,
        [data-testid="stNumberInputStepUp"]:hover,
        .stNumberInput button:hover {{
            background-color: var(--step-btn-hover) !important;
        }}
        [data-testid="stNumberInputStepDown"] svg,
        [data-testid="stNumberInputStepUp"] svg,
        .stNumberInput button svg {{
            fill: var(--input-fg) !important;
            color: var(--input-fg) !important;
        }}

        /* CRITICAL: Selectboxes (both BaseWeb & Streamlit 1.65 react-aria-ComboBox) + Popover Menus */
        [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"],
        [data-testid="stSelectbox"] .react-aria-ComboBox input,
        [data-testid="stSelectbox"] .react-aria-ComboBox button,
        [data-testid="stSelectbox"] button[aria-label="Open"],
        [data-testid="stSelectbox"] button[aria-label="Clear value"],
        [data-baseweb="select"] > div,
        [data-baseweb="select"] > div > div,
        [data-baseweb="select"] [class*="control"],
        [data-baseweb="select"] span,
        [data-baseweb="select"] input,
        [data-baseweb="select"] div {{
            background-color: var(--input-bg) !important;
            color: var(--input-fg) !important;
            -webkit-text-fill-color: var(--input-fg) !important;
            border-color: var(--input-border) !important;
        }}
        [data-testid="stSelectbox"] .react-aria-ComboBox button svg,
        [data-testid="stSelectbox"] button[aria-label="Open"] svg,
        [data-baseweb="select"] svg {{
            fill: var(--input-fg) !important;
            color: var(--input-fg) !important;
            stroke: var(--input-fg) !important;
        }}

        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="popover"] div,
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] div,
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: var(--menu-bg) !important;
            color: var(--input-fg) !important;
        }}
        [data-baseweb="popover"] > div,
        ul[role="listbox"] {{
            border: 1px solid var(--input-border) !important;
            border-radius: 10px !important;
        }}
        li[role="option"],
        li[role="option"] *,
        [data-baseweb="menu"] li,
        [data-baseweb="menu"] li *,
        [data-baseweb="popover"] li,
        [data-baseweb="popover"] li * {{
            background-color: var(--menu-bg) !important;
            color: var(--input-fg) !important;
            -webkit-text-fill-color: var(--input-fg) !important;
        }}
        li[role="option"]:hover,
        li[role="option"]:hover *,
        [data-baseweb="menu"] li:hover,
        [data-baseweb="menu"] li:hover * {{
            background-color: var(--menu-hover) !important;
        }}
        li[role="option"][aria-selected="true"],
        li[role="option"][aria-selected="true"] * {{
            background-color: var(--menu-selected) !important;
            font-weight: 600 !important;
        }}

        /* Sliders, Tabs, Expanders, Bordered Containers & Metrics */
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"],
        [data-testid="stThumbValue"] {{
            color: var(--text-main) !important;
        }}
        button[data-baseweb="tab"] {{
            color: var(--text-muted) !important;
            font-weight: 600 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--text-main) !important;
        }}
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--bg-card) !important;
            border-color: var(--border-strong) !important;
            border-radius: 14px !important;
            box-shadow: var(--shadow-card);
        }}
        [data-testid="stExpander"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary svg {{
            color: var(--text-main) !important;
            fill: var(--text-main) !important;
        }}
        [data-testid="stMetric"] {{
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-soft) !important;
            border-radius: 12px !important;
            padding: 0.7rem 0.85rem !important;
            box-shadow: var(--shadow-card);
        }}
        [data-testid="stMetricLabel"] p {{
            color: var(--text-muted) !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stMetricValue"] div {{
            color: var(--text-main) !important;
            font-size: 1.42rem !important;
            line-height: 1.25 !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }}

        /* Primary Action Buttons (Light: #0F0F10 bg / #FFFFFF text | Dark: #FACC15 bg / #0F172A text) */
        div.stButton > button[kind="primary"],
        div.stDownloadButton > button[kind="primary"] {{
            background: var(--btn-pri-bg) !important;
            color: var(--btn-pri-fg) !important;
            -webkit-text-fill-color: var(--btn-pri-fg) !important;
            border: 1px solid var(--btn-pri-bg) !important;
            border-radius: 10px !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            padding: 0.45rem 0.78rem !important;
            transition: all 0.15s ease !important;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
        }}
        div.stButton > button[kind="primary"] p,
        div.stButton > button[kind="primary"] span,
        div.stButton > button[kind="primary"] code,
        div.stDownloadButton > button[kind="primary"] p,
        div.stDownloadButton > button[kind="primary"] span,
        div.stDownloadButton > button[kind="primary"] code {{
            color: var(--btn-pri-fg) !important;
            -webkit-text-fill-color: var(--btn-pri-fg) !important;
            background-color: transparent !important;
            border: none !important;
            padding: 0 !important;
            font-weight: 600 !important;
        }}
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button[kind="primary"]:hover {{
            background: var(--btn-pri-hover) !important;
            border-color: var(--btn-pri-hover) !important;
            transform: translateY(-1px);
        }}

        /* Secondary / Pill Buttons */
        div.stButton > button[kind="secondary"],
        div.stDownloadButton > button[kind="secondary"] {{
            background-color: var(--btn-sec-bg) !important;
            color: var(--btn-sec-fg) !important;
            -webkit-text-fill-color: var(--btn-sec-fg) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            transition: all 0.14s ease !important;
        }}
        div.stButton > button[kind="secondary"] p,
        div.stButton > button[kind="secondary"] span {{
            color: var(--btn-sec-fg) !important;
            -webkit-text-fill-color: var(--btn-sec-fg) !important;
        }}
        div.stButton > button[kind="secondary"]:hover:not(:disabled) {{
            background-color: var(--btn-sec-hover) !important;
            border-color: var(--text-main) !important;
        }}
        div.stButton > button:disabled {{
            background-color: var(--pill-lock-bg) !important;
            border: 1px solid var(--border-soft) !important;
            opacity: 0.7 !important;
            cursor: not-allowed !important;
        }}
        div.stButton > button:disabled p,
        div.stButton > button:disabled span {{
            color: var(--pill-lock-fg) !important;
            -webkit-text-fill-color: var(--pill-lock-fg) !important;
        }}

        /* ElevenLabs Cards & Surfaces */
        .el-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.85rem;
            margin-bottom: 1.15rem;
            border-bottom: 1px solid var(--border-soft);
        }}
        .el-brand {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }}
        .el-brand-dot {{
            width: 11px;
            height: 11px;
            border-radius: 3px;
            background: var(--btn-pri-bg);
            display: inline-block;
        }}
        .el-brand-name {{
            font-size: 1.05rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-main);
        }}
        .el-pill {{
            display: inline-block;
            padding: 0.18rem 0.58rem;
            font-size: 0.72rem;
            font-weight: 600;
            border-radius: 999px;
            background: var(--bg-subtle);
            color: var(--text-muted);
            border: 1px solid var(--border-soft);
            white-space: nowrap;
            flex-shrink: 0;
        }}
        .el-pill-done {{
            background: var(--pill-done-bg);
            color: var(--pill-done-fg);
            border-color: transparent;
        }}

        .el-hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            color: var(--text-main);
            margin: 0.35rem 0 0.35rem 0;
            line-height: 1.18;
        }}
        .el-hero-sub {{
            font-size: 0.96rem;
            color: var(--text-muted);
            margin-bottom: 1.35rem;
        }}

        .el-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-strong);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: var(--shadow-card);
        }}
        .el-card-subtle {{
            background: var(--bg-subtle);
            border: 1px solid var(--border-soft);
            border-radius: 12px;
            padding: 0.85rem 1.05rem;
            margin: 0.55rem 0 0.9rem 0;
            font-size: 0.88rem;
            color: var(--text-main);
        }}

        /* 4-Card Telemetry Grid */
        .el-telemetry-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1.1rem 0;
        }}
        .el-tcard {{
            background: var(--bg-card);
            border: 1px solid var(--border-strong);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: var(--shadow-card);
        }}
        .el-tcard-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            font-weight: 600;
            margin-bottom: 0.25rem;
        }}
        .el-tcard-val {{
            font-size: 1.14rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text-main);
        }}
        .el-tcard-sub {{
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 0.22rem;
        }}

        /* Progress Bar */
        .el-prog-track {{
            width: 100%;
            height: 6px;
            background: var(--bg-subtle);
            border-radius: 999px;
            overflow: hidden;
            margin: 0.5rem 0;
        }}
        .el-prog-fill {{
            height: 100%;
            background: var(--btn-pri-bg);
            border-radius: 999px;
        }}

        /* Full-Screen Theme-Aware Circular Loading Overlay */
        .drp-loading-backdrop {{
            position: fixed;
            inset: 0;
            z-index: 999999;
            background: var(--overlay-bg);
            backdrop-filter: blur(8px);
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .drp-loading-modal {{
            background: var(--bg-card);
            border: 1px solid var(--border-strong);
            border-radius: 18px;
            padding: 2.1rem 2.5rem;
            max-width: 440px;
            width: 90%;
            text-align: center;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.16);
        }}
        .drp-circle-spinner {{
            width: 64px;
            height: 64px;
            margin: 0 auto 1.15rem auto;
            border-radius: 50%;
            border: 5px solid var(--spinner-track);
            border-top-color: var(--spinner-head);
            border-right-color: var(--spinner-head);
            animation: drpSpin 0.8s cubic-bezier(0.45, 0.05, 0.55, 0.95) infinite;
        }}
        @keyframes drpSpin {{
            to {{ transform: rotate(360deg); }}
        }}
        .drp-loading-title {{
            color: var(--text-main);
            font-size: 1.1rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.35rem;
        }}
        .drp-loading-detail {{
            color: var(--text-muted);
            font-size: 0.87rem;
            line-height: 1.45;
        }}

        /* Completion Modal (@st.dialog) matching ElevenLabs Light & Dark Themes */
        [data-testid="stDialog"] [role="dialog"],
        div[role="dialog"] {{
            background-color: var(--bg-card) !important;
            color: var(--text-main) !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 16px !important;
            box-shadow: 0 24px 64px rgba(0, 0, 0, 0.25) !important;
        }}
        [data-testid="stDialog"] [role="dialog"] h1,
        [data-testid="stDialog"] [role="dialog"] h2,
        [data-testid="stDialog"] [role="dialog"] h3,
        [data-testid="stDialog"] [role="dialog"] p,
        [data-testid="stDialog"] [role="dialog"] span,
        [data-testid="stDialog"] [role="dialog"] div {{
            color: var(--text-main);
        }}
        [data-testid="stDialog"] button[aria-label="Close"] svg {{
            fill: var(--text-main) !important;
            color: var(--text-main) !important;
        }}
        .drp-modal-summary {{
            background: var(--bg-subtle);
            border: 1px solid var(--border-soft);
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            margin: 0.35rem 0 0.9rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


inject_theme_css(st.session_state["theme"])


# ---------------------------------------------------------------------------
# Loading Popup, Continuous Beep-Beep Alarm & Plot Styler
# ---------------------------------------------------------------------------
loading_overlay_slot = st.empty()


def _format_inline_code_html(text: str) -> str:
    """Escapes HTML and converts inline backticks `foo` into styled <code>foo</code> chips."""
    safe = _html.escape(str(text or ""))
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)


@contextlib.contextmanager
def circular_loading_popup(title: str, detail: str = "Running computation on WSL2..."):
    """Theme-aware full-screen modal overlay with animated circular spinner."""
    title_html = _format_inline_code_html(title)
    detail_html = _format_inline_code_html(detail)
    loading_overlay_slot.markdown(
        f"""
        <div class="drp-loading-backdrop">
            <div class="drp-loading-modal">
                <div class="drp-circle-spinner"></div>
                <div class="drp-loading-title">{title_html}</div>
                <div class="drp-loading-detail">{detail_html}</div>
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
    st.session_state["alarm_active"] = True
    st.session_state["alarm_title"] = title
    st.session_state["alarm_msg"] = message
    st.session_state["alarm_nonce"] = int(st.session_state.get("alarm_nonce", 0)) + 1


def _dismiss_alarm_callback() -> None:
    st.session_state["alarm_active"] = False


def _render_completion_modal_body() -> None:
    """Renders completion summary, continuous Web Audio 'beep-beep', and OK — Stop Alarm button."""
    nonce = st.session_state.get("alarm_nonce", 1)
    title_html = _format_inline_code_html(st.session_state.get("alarm_title", "Process Completed"))
    msg_html = _format_inline_code_html(st.session_state.get("alarm_msg", ""))

    st.markdown(
        f"""
        <div class="drp-modal-summary">
            <div style="font-weight:700;font-size:1.02rem;letter-spacing:-0.01em;margin-bottom:0.35rem;">
                🔔 {title_html}
            </div>
            <div style="font-size:0.9rem;line-height:1.5;color:var(--text-main);">
                {msg_html}
            </div>
        </div>
        <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:0.85rem;">
            Continuous <b>beep-beep</b> audio alert plays every 1.5 seconds until you click <b>OK — Stop Alarm</b> or close this window.
        </div>
        """,
        unsafe_allow_html=True,
    )

    components.html(
        f"""
        <script>
        (function() {{
            const AudioCtx = window.AudioContext || window.webkitAudioContext;
            if (!AudioCtx) return;
            const ctx = new AudioCtx();
            let stopped = false;

            function singleTone(freq, startOffset, duration, peakGain) {{
                if (stopped) return;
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
                if (stopped) return;
                if (ctx.state === "suspended") {{
                    ctx.resume().catch(() => {{}});
                }}
                singleTone(880, 0.00, 0.13, 0.22);
                singleTone(1046.5, 0.19, 0.15, 0.24);
            }}

            function cleanup() {{
                if (stopped) return;
                stopped = true;
                clearInterval(timerId);
                try {{ ctx.close(); }} catch (e) {{}}
            }}

            try {{
                if (window.parent && window.parent.document) {{
                    window.parent.document.addEventListener("pointerdown", function unlock() {{
                        if (!stopped && ctx.state === "suspended") ctx.resume();
                    }}, {{ once: true }});
                }}
            }} catch (e) {{}}

            playBeepBeep();
            const timerId = setInterval(playBeepBeep, 1500);

            window.addEventListener("pagehide", cleanup);
            window.addEventListener("beforeunload", cleanup);
            window.addEventListener("unload", cleanup);
        }})();
        // nonce={nonce}
        </script>
        """,
        height=0,
    )

    if st.button(
        "✅ OK — Stop Alarm",
        key=f"btn_stop_alarm_modal_{nonce}",
        type="primary",
        use_container_width=True,
    ):
        st.session_state["alarm_active"] = False
        st.rerun()


if hasattr(st, "dialog"):
    try:
        @st.dialog("Process Completed", on_dismiss=_dismiss_alarm_callback)
        def _show_completion_dialog() -> None:
            _render_completion_modal_body()
    except TypeError:
        @st.dialog("Process Completed")
        def _show_completion_dialog() -> None:
            _render_completion_modal_body()
else:
    def _show_completion_dialog() -> None:
        with st.container(border=True):
            _render_completion_modal_body()


def maybe_open_completion_modal() -> None:
    """Automatically opens the centered completion modal pop-up when alarm_active is True."""
    if st.session_state.get("alarm_active", False):
        _show_completion_dialog()


def style_plot_axes(fig: plt.Figure, axes_list: list[Any], theme: str | None = None) -> None:
    """Styles Matplotlib figures cleanly to match Light or Dark mode."""
    th = theme or st.session_state.get("theme", "light")
    if th == "dark":
        fig.patch.set_facecolor("#151D30")
        for ax in axes_list:
            ax.set_facecolor("#0F1626")
            ax.title.set_color("#F8FAFC")
            ax.xaxis.label.set_color("#CBD5E1")
            ax.yaxis.label.set_color("#CBD5E1")
            ax.tick_params(colors="#94A3B8")
            for sp in ax.spines.values():
                sp.set_color("#2B3A5A")
    else:
        fig.patch.set_facecolor("#FFFFFF")
        for ax in axes_list:
            ax.set_facecolor("#FAFAFA")
            ax.title.set_color("#0F0F10")
            ax.xaxis.label.set_color("#374151")
            ax.yaxis.label.set_color("#374151")
            ax.tick_params(colors="#6B7280")
            for sp in ax.spines.values():
                sp.set_color("#E5E7EB")


# ---------------------------------------------------------------------------
# Bidirectional Synced Slider + Number Input Helper
# ---------------------------------------------------------------------------
def synced_slider_number(
    label: str,
    base_key: str,
    min_val: int,
    max_val: int,
    default_val: int,
    step: int = 1,
) -> int:
    """
    Renders a side-by-side Slider + Number Input pair synchronized two-ways via
    `st.session_state` and `on_change` callbacks, safely clamped to `[min_val, max_val]`.
    """
    lo = int(min_val)
    hi = int(max(min_val, max_val))
    cur = int(np.clip(st.session_state.get(base_key, default_val), lo, hi))
    sld_key = f"{base_key}__sld"
    num_key = f"{base_key}__num"

    st.session_state[base_key] = cur
    st.session_state[sld_key] = int(np.clip(st.session_state.get(sld_key, cur), lo, hi))
    st.session_state[num_key] = int(np.clip(st.session_state.get(num_key, cur), lo, hi))
    # Keep both widgets aligned to canonical value on programmatic/preset updates
    if st.session_state[sld_key] != cur:
        st.session_state[sld_key] = cur
    if st.session_state[num_key] != cur:
        st.session_state[num_key] = cur

    def _on_sld_change() -> None:
        v = int(np.clip(st.session_state[sld_key], lo, hi))
        st.session_state[base_key] = v
        st.session_state[num_key] = v
        st.session_state[sld_key] = v

    def _on_num_change() -> None:
        v = int(np.clip(st.session_state[num_key], lo, hi))
        st.session_state[base_key] = v
        st.session_state[sld_key] = v
        st.session_state[num_key] = v

    st.markdown(
        f"<div style='font-size:0.82rem;font-weight:600;margin-bottom:0.15rem;'>{label} "
        f"<span style='color:var(--text-muted);font-weight:400;'>[{lo} .. {hi}]</span></div>",
        unsafe_allow_html=True,
    )
    c_sld, c_num = st.columns([2.2, 1.0])
    if hi <= lo:
        c_sld.caption(f"Fixed at `{lo}` (full axis)")
        c_num.number_input(
            label,
            min_value=lo,
            max_value=hi,
            value=lo,
            disabled=True,
            label_visibility="collapsed",
            key=f"{num_key}_fixed",
        )
        return lo

    c_sld.slider(
        label,
        min_value=lo,
        max_value=hi,
        step=step,
        key=sld_key,
        on_change=_on_sld_change,
        label_visibility="collapsed",
    )
    c_num.number_input(
        label,
        min_value=lo,
        max_value=hi,
        step=step,
        key=num_key,
        on_change=_on_num_change,
        label_visibility="collapsed",
    )
    return int(st.session_state[base_key])


def set_synced_value(base_key: str, val: int) -> None:
    """Programmatically updates canonical value + both widget keys."""
    iv = int(val)
    st.session_state[base_key] = iv
    st.session_state[f"{base_key}__sld"] = iv
    st.session_state[f"{base_key}__num"] = iv


# ---------------------------------------------------------------------------
# Cached Lazy Sub-Volume Readers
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
    _ = file_count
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
# Reusable Pore Modeling Variation Widget (Project v3.0 Layout)
# ---------------------------------------------------------------------------
def render_project_pore_variation_widget(context_key: str, project_dir: Path, active_sub: str) -> None:
    d01 = project_dir / "01_subvolumes"
    mask_path = d01 / f"{active_sub}_pore_mask.npy"
    if not mask_path.exists():
        return

    meta = eng.load_project(project_dir)
    proj_vox = float(meta.get("voxel_um", 2.25))

    with st.expander(f"🧬 Pore Modeling Variation — Create Modified Pore Structure from `{active_sub}`", expanded=False):
        st.caption(
            "Generate diagenetic or fractured pore variations (Dissolution, Cementation, Opening/Closing, "
            "or Synthetic Planar Micro-Fractures). Automatically exports `Data_*.txt`, `.dat`, and `.vti` inside this project."
        )
        vc1, vc2, vc3 = st.columns([1.6, 1.1, 1.3])
        var_type = vc1.selectbox(
            "Variation Operator",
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
                "Fracture Plane",
                options=["XY (Normal Z)", "XZ (Normal Y)", "YZ (Normal X)"],
                key=f"pvar_plane_{context_key}",
            )
            fc1, fc2 = st.columns(2)
            frac_ap = int(fc1.slider("Fracture Aperture (vox)", 1, 8, 2, key=f"pvar_ap_{context_key}"))
            frac_pos = int(fc2.slider("Plane Position (%)", 10, 90, 50, step=5, key=f"pvar_pos_{context_key}"))
            suggested_name = f"{active_sub}_frac{frac_plane.split()[0]}{frac_ap}"
        else:
            iters = int(vc2.slider("Radius / Iterations (vox)", 1, 5, 1, key=f"pvar_iter_{context_key}"))
            suggested_name = f"{active_sub}_{suffix_map[var_type]}{iters}"

        new_var_name = vc3.text_input(
            "New Variation Sub-Sample Name",
            value=suggested_name,
            key=f"pvar_name_{context_key}",
        ).strip()

        switch_immediately = st.checkbox(
            "Switch active sub-sample to this variation after generating",
            value=True,
            key=f"pvar_sw_{context_key}",
        )

        if st.button(
            f"Generate Variation `{new_var_name}`",
            key=f"pvar_btn_{context_key}",
            type="secondary",
            use_container_width=True,
        ):
            if not new_var_name:
                st.error("Sub-sample name cannot be empty.")
            else:
                with circular_loading_popup(
                    f"Generating Pore Variation `{new_var_name}`",
                    f"Applying {var_type} to `{active_sub}` and writing solver & ParaView files...",
                ):
                    base_mask = np.load(mask_path)
                    base_info = meta.get("subsamples", {}).get(active_sub, {})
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
                    prev_active = meta.get("active_sub", active_sub)

                    eng.save_project_subvolume(
                        project_dir=project_dir,
                        sub_name=new_var_name,
                        pore_mask=new_mask,
                        voxel_um=float(base_info.get("voxel_um", proj_vox)),
                        extra_summary={
                            "parent_sample": active_sub,
                            "variation_type": desc,
                            "porosity_parent_pct": round(phi_before, 3),
                            "porosity_delta_pct": round(phi_after - phi_before, 3),
                            "x0": base_info.get("x0"),
                            "y0": base_info.get("y0"),
                            "z0": base_info.get("z0"),
                        },
                    )
                    if not switch_immediately:
                        m_reload = eng.load_project(project_dir)
                        m_reload["active_sub"] = prev_active
                        eng.save_project(project_dir, m_reload)

                trigger_completion_alarm(
                    f"Pore Variation `{new_var_name}` Ready",
                    f"{desc} | Porosity shifted from {phi_before:.2f}% → {phi_after:.2f}% (Δφ = {phi_after - phi_before:+.2f}%).",
                )
                st.rerun()


# ---------------------------------------------------------------------------
# Navigation Helpers
# ---------------------------------------------------------------------------
def open_project_workspace(project_dir: str | Path) -> None:
    pdir = Path(project_dir)
    meta = eng.load_project(pdir)
    gates = eng.verify_project_gates(pdir, meta.get("active_sub"))
    st.session_state["active_project_dir"] = str(pdir)
    st.session_state["view_mode"] = "workspace"
    st.session_state["active_step"] = gates["max_unlocked"]


def _toggle_theme_callback() -> None:
    st.session_state["theme"] = "dark" if st.session_state.get("theme", "light") == "light" else "light"


# ---------------------------------------------------------------------------
# Left Sidebar — Compact ElevenLabs Navigation
# ---------------------------------------------------------------------------
all_projects = eng.list_projects(projects_root)
has_valid_active_proj = (
    bool(st.session_state["active_project_dir"])
    and (Path(st.session_state["active_project_dir"]) / "project.json").exists()
)
if not has_valid_active_proj and all_projects:
    st.session_state["active_project_dir"] = all_projects[0]["project_dir"]
    has_valid_active_proj = True

with st.sidebar:
    st.markdown(
        """
        <div style="display:flex;align-items:center;justify-content:space-between;padding:0.2rem 0 0.9rem 0;">
            <div style="display:flex;align-items:center;gap:0.5rem;">
                <span class="el-brand-dot"></span>
                <span style="font-weight:800;font-size:1.05rem;letter-spacing:-0.02em;">Geotom DRP</span>
            </div>
            <span class="el-pill">v3.0</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "🏠  Home (Projects)",
        type="primary" if st.session_state["view_mode"] == "home" else "secondary",
        use_container_width=True,
    ):
        st.session_state["view_mode"] = "home"
        st.rerun()

    active_proj_label = "🧪  Active Project"
    if has_valid_active_proj:
        try:
            ap_meta = eng.load_project(st.session_state["active_project_dir"])
            active_proj_label = f"🧪  {ap_meta['project_name'][:20]}"
        except Exception:
            pass

    if st.button(
        active_proj_label,
        type="primary" if st.session_state["view_mode"] == "workspace" else "secondary",
        disabled=not has_valid_active_proj,
        use_container_width=True,
    ):
        st.session_state["view_mode"] = "workspace"
        st.rerun()

    if st.button(
        "⚙️  Solver Settings",
        type="primary" if st.session_state["view_mode"] == "settings" else "secondary",
        use_container_width=True,
    ):
        st.session_state["view_mode"] = "settings"
        st.rerun()

    st.divider()
    st.caption("PINNED / RECENT PROJECTS")
    if not all_projects:
        st.caption("No projects yet. Click **+ New Project** on Home.")
    else:
        for pm in all_projects[:8]:
            pin_icon = "★" if pm.get("pinned") else "○"
            g_info = pm.get("_gates", {})
            done_n = g_info.get("completed_count", 0)
            if st.button(
                f"{pin_icon} {pm['project_name'][:18]}  ({done_n}/5)",
                key=f"sb_proj_{pm['slug']}",
                type="secondary",
                use_container_width=True,
            ):
                open_project_workspace(pm["project_dir"])
                st.rerun()


# ---------------------------------------------------------------------------
# Top Header Bar with Light / Dark Mode Toggle (Top-Right)
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([5.0, 1.6])
with hdr_left:
    crumb = "Projects"
    if st.session_state["view_mode"] == "workspace" and has_valid_active_proj:
        cur_m = eng.load_project(st.session_state["active_project_dir"])
        crumb = f"Projects  /  {cur_m['project_name']}"
    elif st.session_state["view_mode"] == "settings":
        crumb = "Workspace  /  Solver Settings"
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:0.65rem;padding-top:0.25rem;">
            <span class="el-brand-name">Geotom DRP Studio</span>
            <span style="color:var(--text-muted);font-size:0.88rem;">/ &nbsp;{crumb}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    toggle_label = "🌙 Dark Mode" if st.session_state["theme"] == "light" else "☀️ Light Mode"
    st.button(
        toggle_label,
        key="btn_theme_toggle",
        type="secondary",
        use_container_width=True,
        on_click=_toggle_theme_callback,
    )

st.markdown("<hr style='border:none;border-top:1px solid var(--border-soft);margin:0.55rem 0 1.2rem 0;'>", unsafe_allow_html=True)


# ===========================================================================
# VIEW 1: SOLVER SETTINGS (100% Portable Relative Defaults + Browse File)
# ===========================================================================
if st.session_state["view_mode"] == "settings":
    st.markdown("<h2 style='margin-bottom:0.2rem;'>Local WSL2 Solver & Workspace Settings</h2>", unsafe_allow_html=True)
    st.caption(
        "Bundled Fortran templates (`solvers/amodel.f`, `solvers/elas3d_mpi.f`) and Palabos auto-detection work "
        "out-of-the-box on any WSL2 laptop. Use Browse File/Folder to override manually."
    )

    # Apply any pending picker updates BEFORE widget instantiation
    for sk_pending, sk_input in (
        ("_pending_set_proot", "set_proot_in"),
        ("_pending_set_amodel", "set_amodel_in"),
        ("_pending_set_elas", "set_elas_in"),
        ("_pending_set_palabos", "set_palabos_in"),
    ):
        if sk_pending in st.session_state:
            st.session_state[sk_input] = st.session_state.pop(sk_pending)

    if "set_proot_in" not in st.session_state:
        st.session_state["set_proot_in"] = str(projects_root)
    if "set_amodel_in" not in st.session_state:
        st.session_state["set_amodel_in"] = str(amodel_tpl)
    if "set_elas_in" not in st.session_state:
        st.session_state["set_elas_in"] = str(elas3d_tpl)
    if "set_palabos_in" not in st.session_state:
        st.session_state["set_palabos_in"] = palabos_bin_str

    with st.container(border=True):
        # 1. Projects Root Folder
        st.markdown("<div style='font-size:0.86rem;font-weight:600;margin-bottom:0.2rem;'>Projects Root Directory (WSL2)</div>", unsafe_allow_html=True)
        pr_c1, pr_c2 = st.columns([3.2, 1.1])
        s_proot = pr_c1.text_input("Projects Root", key="set_proot_in", label_visibility="collapsed")
        if pr_c2.button("📁 Browse Folder", key="btn_browse_proot", type="secondary", use_container_width=True):
            picked, err = eng.pick_folder_windows_dialog(s_proot, timeout_sec=120)
            if err:
                st.warning(err)
            elif picked:
                st.session_state["_pending_set_proot"] = picked
                st.rerun()

        # 2. amodel.f Template
        st.markdown("<div style='font-size:0.86rem;font-weight:600;margin:0.55rem 0 0.2rem 0;'>NIST Resistivity Template (<code>amodel.f</code>)</div>", unsafe_allow_html=True)
        am_c1, am_c2 = st.columns([3.2, 1.1])
        s_amodel = am_c1.text_input("amodel.f", key="set_amodel_in", label_visibility="collapsed")
        if am_c2.button("📁 Browse File", key="btn_browse_amodel", type="secondary", use_container_width=True):
            picked, err = eng.pick_file_windows_dialog(
                title="Pilih Template Fortran amodel.f",
                initial_dir=s_amodel,
                file_filter="Fortran Source (*.f;*.f90;*.for)|*.f;*.f90;*.for|All Files (*.*)|*.*",
                timeout_sec=120,
            )
            if err:
                st.warning(err)
            elif picked:
                st.session_state["_pending_set_amodel"] = picked
                st.rerun()

        # 3. elas3d_mpi.f Template
        st.markdown("<div style='font-size:0.86rem;font-weight:600;margin:0.55rem 0 0.2rem 0;'>Garboczi Elasticity Template (<code>elas3d_mpi.f</code>)</div>", unsafe_allow_html=True)
        el_c1, el_c2 = st.columns([3.2, 1.1])
        s_elas = el_c1.text_input("elas3d_mpi.f", key="set_elas_in", label_visibility="collapsed")
        if el_c2.button("📁 Browse File", key="btn_browse_elas", type="secondary", use_container_width=True):
            picked, err = eng.pick_file_windows_dialog(
                title="Pilih Template Fortran elas3d_mpi.f",
                initial_dir=s_elas,
                file_filter="Fortran Source (*.f;*.f90;*.for)|*.f;*.f90;*.for|All Files (*.*)|*.*",
                timeout_sec=120,
            )
            if err:
                st.warning(err)
            elif picked:
                st.session_state["_pending_set_elas"] = picked
                st.rerun()

        # 4. Compiled Palabos Permeability Binary (+ 1-Click Auto-Install when Missing)
        st.markdown("<div style='font-size:0.86rem;font-weight:600;margin:0.55rem 0 0.2rem 0;'>Compiled Palabos <code>permeability</code> Binary</div>", unsafe_allow_html=True)
        cur_pal_path = eng.windows_to_wsl_path(st.session_state.get("set_palabos_in", ""))
        pal_is_missing = not (bool(cur_pal_path) and Path(cur_pal_path).is_file())

        if pal_is_missing:
            pl_c1, pl_c2, pl_c3, pl_c4 = st.columns([2.1, 0.85, 0.85, 1.45])
        else:
            pl_c1, pl_c2, pl_c3 = st.columns([2.5, 0.9, 0.9])
            pl_c4 = None

        s_pal = pl_c1.text_input(
            "Palabos binary",
            key="set_palabos_in",
            placeholder="Auto-detected from $HOME/palabos or /mnt/*/palabos",
            label_visibility="collapsed",
        )
        if pl_c2.button("📁 Browse File", key="btn_browse_palabos", type="secondary", use_container_width=True):
            picked, err = eng.pick_file_windows_dialog(
                title="Pilih Binary Palabos permeability",
                initial_dir=s_pal,
                file_filter="All Files (*.*)|*.*",
                timeout_sec=120,
            )
            if err:
                st.warning(err)
            elif picked:
                st.session_state["_pending_set_palabos"] = picked
                st.rerun()
        if pl_c3.button("🔍 Auto-Detect", key="btn_autodetect_palabos", type="secondary", use_container_width=True):
            detected_p = eng.auto_detect_palabos(BASE_DIR)
            if detected_p:
                st.session_state["_pending_set_palabos"] = detected_p
                st.rerun()
            else:
                st.warning("Binary Palabos `permeability` tidak ditemukan di `$HOME/palabos`, `/mnt/*/palabos`, maupun PATH.")

        if pl_c4 is not None:
            if pl_c4.button(
                "⚡ Auto-Install & Compile Palabos (WSL2)",
                key="btn_install_palabos",
                type="primary",
                use_container_width=True,
            ):
                with circular_loading_popup(
                    "Installing & Compiling Palabos 3D (WSL2)",
                    "Running `git clone --depth 1 https://gitlab.com/unigespc/palabos.git ~/palabos` and `make -j$(nproc)` (may take 1–3 minutes)...",
                ):
                    ok_inst, bin_path_inst, log_inst = eng.install_and_compile_palabos(base_dir=BASE_DIR)
                st.session_state["palabos_install_log"] = log_inst
                if ok_inst and bin_path_inst:
                    st.session_state["_pending_set_palabos"] = bin_path_inst
                    eng.save_studio_settings(
                        SETTINGS_FILE,
                        {
                            "projects_root": eng.windows_to_wsl_path(s_proot) or str(BASE_DIR / "projects"),
                            "amodel_tpl": eng.windows_to_wsl_path(s_amodel) or str(BASE_DIR / "solvers" / "amodel.f"),
                            "elas_tpl": eng.windows_to_wsl_path(s_elas) or str(BASE_DIR / "solvers" / "elas3d_mpi.f"),
                            "palabos_bin": bin_path_inst,
                            "n_cores": n_cores,
                        },
                    )
                    trigger_completion_alarm(
                        "Palabos 3D Auto-Install Complete",
                        f"Binary `permeability` compiled and configured at `{bin_path_inst}`. Status is now Ready!",
                    )
                    st.rerun()
                else:
                    st.error("Auto-install/compile Palabos gagal. Lihat log build di bawah (atau jalankan `bash setup_wsl.sh`).")

        if st.session_state.get("palabos_install_log"):
            with st.expander("📋 Palabos Auto-Install Build Log", expanded=pal_is_missing):
                st.code(st.session_state["palabos_install_log"][-6000:])

        s_cores = int(st.slider("MPI CPU Cores (`mpirun -np`)", min_value=1, max_value=16, value=n_cores))

        # --- Live Green / Red Health Status Grid for all 6 Required Components ---
        env_status = eng.check_solver_environment(
            eng.windows_to_wsl_path(s_amodel),
            eng.windows_to_wsl_path(s_elas),
            eng.windows_to_wsl_path(s_pal),
        )
        st.markdown("<div style='font-size:0.84rem;font-weight:700;margin:0.75rem 0 0.4rem 0;'>Solver &amp; Compiler Readiness</div>", unsafe_allow_html=True)
        st_cols = st.columns(3)
        for idx_s, comp_key in enumerate(("gfortran", "mpif90", "mpirun", "amodel.f", "elas3d_mpi.f", "Palabos")):
            info_s = env_status[comp_key]
            ok_s = info_s["ok"]
            dot_bg = "#ECFDF5" if (ok_s and st.session_state["theme"] == "light") else (
                "rgba(16,185,129,0.16)" if ok_s else (
                    "#FEF2F2" if st.session_state["theme"] == "light" else "rgba(239,68,68,0.16)"
                )
            )
            dot_fg = "#047857" if (ok_s and st.session_state["theme"] == "light") else (
                "#34D399" if ok_s else (
                    "#B91C1C" if st.session_state["theme"] == "light" else "#F87171"
                )
            )
            badge_txt = "🟢 Ready" if ok_s else "🔴 Missing"
            sub_txt = info_s["path"] if ok_s else "Not found — install or browse path"
            st_cols[idx_s % 3].markdown(
                f"""
                <div class="el-tcard" style="margin-bottom:0.55rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                        <span style="font-weight:700;font-size:0.86rem;"><code>{info_s['label']}</code></span>
                        <span style="background:{dot_bg};color:{dot_fg};font-size:0.72rem;font-weight:700;padding:0.15rem 0.52rem;border-radius:999px;white-space:nowrap;">
                            {badge_txt}
                        </span>
                    </div>
                    <div class="el-tcard-sub" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="{_html.escape(sub_txt)}">
                        {_html.escape(sub_txt)}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        act_s1, act_s2 = st.columns([2.0, 1.2])
        if act_s1.button("Save Settings", type="primary", use_container_width=True):
            norm_amodel = eng.windows_to_wsl_path(s_amodel)
            norm_elas = eng.windows_to_wsl_path(s_elas)
            norm_pal = eng.windows_to_wsl_path(s_pal)
            eng.save_studio_settings(
                SETTINGS_FILE,
                {
                    "projects_root": eng.windows_to_wsl_path(s_proot) or str(BASE_DIR / "projects"),
                    "amodel_tpl": norm_amodel or str(BASE_DIR / "solvers" / "amodel.f"),
                    "elas_tpl": norm_elas or str(BASE_DIR / "solvers" / "elas3d_mpi.f"),
                    "palabos_bin": norm_pal,
                    "n_cores": s_cores,
                },
            )
            st.success("Settings saved cleanly.")
            st.rerun()

        if act_s2.button("↺ Reset to Bundled Defaults", type="secondary", use_container_width=True):
            st.session_state["_pending_set_proot"] = str(BASE_DIR / "projects")
            st.session_state["_pending_set_amodel"] = str(BASE_DIR / "solvers" / "amodel.f")
            st.session_state["_pending_set_elas"] = str(BASE_DIR / "solvers" / "elas3d_mpi.f")
            st.session_state["_pending_set_palabos"] = eng.auto_detect_palabos(BASE_DIR)
            st.rerun()


# ===========================================================================
# VIEW 2: HOME / PROJECTS ("What rock sample would you like to analyze?")
# ===========================================================================
elif st.session_state["view_mode"] == "home":
    st.markdown('<span class="el-pill">DIGITAL ROCK PHYSICS STUDIO 3.0</span>', unsafe_allow_html=True)
    st.markdown('<h1 class="el-hero-title">What rock sample would you like to analyze?</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="el-hero-sub">'
        "Create a zero-setup project from any micro-CT <code>.raw</code> volume or <code>BMP/TIFF/PNG</code> slice sequence. "
        "All working folders and ParaView exports are organized automatically."
        "</p>",
        unsafe_allow_html=True,
    )

    act_c1, act_c2 = st.columns([1.4, 4.0])
    if act_c1.button("＋ New Project", type="primary", use_container_width=True):
        st.session_state["show_new_project"] = not st.session_state.get("show_new_project", False)

    # Expand New Project wizard automatically when there are no projects yet
    if not all_projects:
        st.session_state["show_new_project"] = True

    if st.session_state.get("show_new_project", False):
        with st.container(border=True):
            st.subheader("Create New DRP Project")

            candidates = eng.list_candidate_data_folders()
            # Apply pending Browse/Dropdown selections BEFORE instantiating text_input widgets
            if "_pending_np_folder" in st.session_state:
                pend_f = st.session_state.pop("_pending_np_folder")
                st.session_state["np_folder"] = pend_f
                st.session_state["np_folder_input"] = pend_f
            if "_pending_np_name" in st.session_state:
                pend_n = st.session_state.pop("_pending_np_name")
                st.session_state["np_name"] = pend_n

            if "np_folder" not in st.session_state:
                default_f = candidates[0] if candidates else ""
                st.session_state["np_folder"] = default_f
                st.session_state["np_folder_input"] = default_f
            if "np_folder_input" not in st.session_state:
                st.session_state["np_folder_input"] = st.session_state["np_folder"]
            if "np_name" not in st.session_state:
                st.session_state["np_name"] = ""

            def _sync_manual_folder() -> None:
                norm = eng.windows_to_wsl_path(st.session_state.get("np_folder_input", ""))
                st.session_state["np_folder"] = norm
                st.session_state["np_folder_input"] = norm

            np_col1, np_col2 = st.columns([1.4, 2.2])
            proj_name_in = np_col1.text_input(
                "1. Project Name",
                key="np_name",
                placeholder="e.g. Kirby Sandstone Core A",
            )

            with np_col2:
                st.markdown(
                    "<div style='font-size:0.86rem;font-weight:500;margin-bottom:0.25rem;'>2. Select Rock Data Folder</div>",
                    unsafe_allow_html=True,
                )
                fb_c1, fb_c2 = st.columns([1.25, 2.15])
                if fb_c1.button("📁 Browse Folder", type="secondary", use_container_width=True):
                    picked_wsl, pick_err = eng.pick_folder_windows_dialog(
                        st.session_state.get("np_folder", ""),
                        timeout_sec=120,
                    )
                    if pick_err:
                        st.warning(pick_err)
                    elif picked_wsl:
                        st.session_state["_pending_np_folder"] = picked_wsl
                        if not st.session_state.get("np_name", "").strip():
                            st.session_state["_pending_np_name"] = Path(picked_wsl).name
                        st.rerun()

                fb_c2.text_input(
                    "Folder Path (Windows D:\\... or WSL2 /mnt/...)",
                    key="np_folder_input",
                    on_change=_sync_manual_folder,
                    placeholder="/mnt/d/RockData/Sample_01 or D:\\RockData\\Sample_01",
                    label_visibility="collapsed",
                )
                # Ensure live typed path is normalized immediately as well
                cur_typed_norm = eng.windows_to_wsl_path(st.session_state.get("np_folder_input", ""))
                if cur_typed_norm != st.session_state.get("np_folder", ""):
                    st.session_state["np_folder"] = cur_typed_norm

            if candidates:
                with st.expander("Or pick from detected local dataset folders (Fallback Browser)", expanded=False):
                    picked_cand = st.selectbox("Detected Rock Data Folders", options=candidates)
                    if st.button("Use Selected Subfolder", type="secondary"):
                        st.session_state["_pending_np_folder"] = picked_cand
                        if not st.session_state.get("np_name", "").strip():
                            st.session_state["_pending_np_name"] = Path(picked_cand).name
                        st.rerun()

            # Auto-Scan Selected Folder
            detect = eng.auto_detect_rock_folder(st.session_state.get("np_folder", ""))
            if not detect.get("valid"):
                if st.session_state.get("np_folder"):
                    st.warning(detect.get("error", "Invalid folder."))
            else:
                chosen_kind = detect["detected_kind"]
                if chosen_kind == "both":
                    chosen_kind = st.radio(
                        "Folder contains both `.raw` and 2D image files — select input type:",
                        options=["raw", "image_sequence"],
                        format_func=lambda k: "3D Raw Volume (.raw)" if k == "raw" else "BMP / TIFF / PNG Image Sequence",
                        horizontal=True,
                    )

                primary_file = ""
                secondary_file = ""
                raw_dtype = "uint8"
                seq_prefix = ""
                seq_role = "Grayscale CT → Segmentasi Otsu / Threshold"
                raw_single_role = "Pre-Segmented Binary (.raw)"

                if chosen_kind == "image_sequence":
                    s_info = detect["seq_scan"]
                    ox, oy, oz = s_info["dims"]
                    st.markdown(
                        f'<div class="el-card-subtle">'
                        f"✅ <b>Auto-Detected Image Sequence:</b> <code>{ox} × {oy} × {oz}</code> slices "
                        f"({s_info['ext_summary']}, {s_info['total_disk_mb']} MB on disk)"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    ic1, ic2, ic3, ic4 = st.columns([1.3, 1.8, 1.0, 1.0])
                    seq_prefix = ic1.text_input("Filename Prefix Filter (optional)", value="")
                    if seq_prefix.strip():
                        rescan = eng.scan_image_sequence_folder(detect["folder"], prefix_filter=seq_prefix)
                        if rescan["valid"]:
                            s_info = rescan
                            ox, oy, oz = s_info["dims"]
                    seq_role = ic2.selectbox(
                        "Sequence Intensity Role",
                        options=[
                            "Grayscale CT → Segmentasi Otsu / Threshold",
                            "Pre-Segmented Binary / Multi-Phase Image",
                        ],
                        index=1 if s_info.get("is_binary_like") else 0,
                    )
                    vox_in = float(ic3.number_input("Voxel Size (µm)", 0.05, 200.0, 2.25, 0.05))
                    pore_zero_in = ic4.checkbox("Dark / 0 = Pore", value=True)
                    orig_dims_tuple = (ox, oy, oz)
                    can_create = True
                else:
                    r_items = detect["raw_scan"]["files"]
                    r_names = [it["name"] for it in r_items]
                    def_bin_i = next((i for i, n in enumerate(r_names) if "bin" in n.lower()), 0)

                    rc1, rc2, rc3 = st.columns([1.6, 1.6, 1.0])
                    primary_file = rc1.selectbox("Primary `.raw` Volume", options=r_names, index=def_bin_i)
                    p_item = r_items[r_names.index(primary_file)]

                    sec_opts = ["(None — Single .raw File)"] + r_names
                    def_gray_i = 0
                    for idx_r, nm in enumerate(r_names, start=1):
                        if ("gray" in nm.lower() or "filter" in nm.lower()) and nm != primary_file:
                            def_gray_i = idx_r
                            break
                    sec_pick = rc2.selectbox("Optional Grayscale `.raw` Comparison", options=sec_opts, index=def_gray_i)
                    secondary_file = "" if sec_pick == sec_opts[0] else sec_pick
                    raw_dtype = rc3.selectbox("Voxel Data Type", options=["uint8", "uint16", "float32"], index=0)

                    bpp = {"uint8": 1, "uint16": 2, "float32": 4}[raw_dtype]
                    inf_cube = p_item["inferred_cube"].get(raw_dtype)
                    d_val = int(inf_cube) if inf_cube else 1000

                    dc1, dc2, dc3, dc4, dc5 = st.columns([1.0, 1.0, 1.0, 1.1, 1.1])
                    ox = int(dc1.number_input("Original Nx", 1, 4096, d_val, 1))
                    oy = int(dc2.number_input("Original Ny", 1, 4096, d_val, 1))
                    oz = int(dc3.number_input("Original Nz", 1, 4096, d_val, 1))
                    vox_in = float(dc4.number_input("Voxel Size (µm)", 0.05, 200.0, 2.25, 0.05))
                    pore_zero_in = dc5.checkbox("0 / Dark = Pore", value=True)

                    if not secondary_file:
                        raw_single_role = st.selectbox(
                            "Single `.raw` File Role",
                            options=[
                                "Pre-Segmented Binary (.raw)",
                                "Grayscale (.raw) → Segmentasi Otsu / Threshold",
                            ],
                            index=0 if "bin" in primary_file.lower() else 1,
                        )

                    exp_bytes = ox * oy * oz * bpp
                    can_create = p_item["size_bytes"] >= exp_bytes
                    if can_create:
                        st.markdown(
                            f'<div class="el-card-subtle">'
                            f"✅ <b>Auto-Detected 3D Raw Volume:</b> <code>{ox} × {oy} × {oz}</code> voxels "
                            f"({p_item['size_mb']} MB, {raw_dtype})"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.error(
                            f"File `{primary_file}` ({p_item['size_bytes']:,} B) is smaller than "
                            f"{ox}×{oy}×{oz}×{bpp} ({exp_bytes:,} B)."
                        )
                    orig_dims_tuple = (ox, oy, oz)

                if can_create:
                    final_proj_name = proj_name_in.strip() or Path(detect["folder"]).name
                    if st.button("Create Project & Open Step 1 →", type="primary", use_container_width=True):
                        new_meta = eng.create_project(
                            projects_root=projects_root,
                            project_name=final_proj_name,
                            data_folder=detect["folder"],
                            input_type=chosen_kind,
                            orig_dims=orig_dims_tuple,
                            voxel_um=vox_in,
                            pore_is_zero=pore_zero_in,
                            primary_file=primary_file,
                            secondary_file=secondary_file,
                            raw_dtype=raw_dtype,
                            seq_prefix=seq_prefix,
                            seq_role=seq_role,
                            raw_single_role=raw_single_role,
                        )
                        st.session_state["show_new_project"] = False
                        st.session_state["active_project_dir"] = new_meta["project_dir"]
                        st.session_state["view_mode"] = "workspace"
                        st.session_state["active_step"] = 1
                        st.rerun()

    # --- Recent Projects Grid ---
    st.markdown("<h3 style='margin-top:1.4rem;margin-bottom:0.75rem;'>Recent Projects</h3>", unsafe_allow_html=True)
    if not all_projects:
        st.info("No projects created yet. Choose a rock data folder above to create your first DRP project.")
    else:
        grid_cols = st.columns(2)
        for idx_p, pm in enumerate(all_projects):
            gates_p = pm.get("_gates", {})
            done_cnt = gates_p.get("completed_count", 0)
            pct_bar = int(round(done_cnt / 5.0 * 100))
            badge_cls = "el-pill el-pill-done" if done_cnt == 5 else "el-pill"
            src_tag = "BMP/TIFF Sequence" if pm.get("input_type") == "image_sequence" else "3D .RAW Volume"
            od = pm.get("orig_dims", [0, 0, 0])
            n_subs = len(pm.get("subsamples", {}))

            with grid_cols[idx_p % 2]:
                st.markdown(
                    f"""
                    <div class="el-card">
                        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:0.5rem;">
                            <div>
                                <div style="font-weight:700;font-size:1.05rem;letter-spacing:-0.02em;">
                                    {"★ " if pm.get("pinned") else ""}{pm['project_name']}
                                </div>
                                <div style="font-size:0.8rem;color:var(--text-muted);margin-top:0.18rem;">
                                    {src_tag} &nbsp;•&nbsp; {od[0]}×{od[1]}×{od[2]} &nbsp;•&nbsp; {pm.get('voxel_um', 2.25)} µm/vox &nbsp;•&nbsp; {n_subs} sub-sample(s)
                                </div>
                            </div>
                            <span class="{badge_cls}">{gates_p.get('progress_label', 'Step 1/5')}</span>
                        </div>
                        <div class="el-prog-track"><div class="el-prog-fill" style="width:{pct_bar}%;"></div></div>
                        <div style="font-size:0.76rem;color:var(--text-muted);">
                            <code>{pm.get('data_folder', '')}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                bc1, bc2 = st.columns([3.2, 1.0])
                if bc1.button("Open Project →", key=f"home_open_{pm['slug']}", type="primary", use_container_width=True):
                    open_project_workspace(pm["project_dir"])
                    st.rerun()
                pin_lbl = "Unpin" if pm.get("pinned") else "☆ Pin"
                if bc2.button(pin_lbl, key=f"home_pin_{pm['slug']}", type="secondary", use_container_width=True):
                    m_upd = eng.load_project(pm["project_dir"])
                    m_upd["pinned"] = not bool(m_upd.get("pinned"))
                    eng.save_project(pm["project_dir"], m_upd)
                    st.rerun()


# ===========================================================================
# VIEW 3: ACTIVE PROJECT WORKSPACE + STRICT 5-STEP GATED PILL STEPPER
# ===========================================================================
elif st.session_state["view_mode"] == "workspace":
    if not has_valid_active_proj:
        st.warning("No active project selected.")
        if st.button("Go to Home (Projects)", type="primary"):
            st.session_state["view_mode"] = "home"
            st.rerun()
        st.stop()

    proj_dir = Path(st.session_state["active_project_dir"])
    proj_meta = eng.load_project(proj_dir)
    d01 = proj_dir / "01_subvolumes"
    d02 = proj_dir / "02_material"
    d03 = proj_dir / "03_physics"
    d04 = proj_dir / "04_pnm"
    d05 = proj_dir / "05_paraview"

    orig_nx, orig_ny, orig_nz = [int(v) for v in proj_meta.get("orig_dims", [1000, 1000, 1000])]
    voxel_um = float(proj_meta.get("voxel_um", 2.25))
    pore_is_zero = bool(proj_meta.get("pore_is_zero", True))

    # Discover saved sub-samples inside 01_subvolumes
    saved_subs = sorted(
        [
            p.name[: -len("_pore_mask.npy")]
            for p in d01.glob("*_pore_mask.npy")
            if p.is_file()
        ],
        key=eng.natural_sort_key,
    )
    active_sub = proj_meta.get("active_sub") or (saved_subs[0] if saved_subs else "Sub_01")
    if saved_subs and active_sub not in saved_subs:
        active_sub = saved_subs[0]
        proj_meta["active_sub"] = active_sub
        eng.save_project(proj_dir, proj_meta)

    # Project Summary Strip + Active Sub-Sample Switcher
    top_c1, top_c2 = st.columns([3.4, 1.6])
    with top_c1:
        src_badge = "BMP/TIFF Sequence" if proj_meta["input_type"] == "image_sequence" else "3D .RAW"
        st.markdown(
            f"""
            <div style="margin-bottom:0.4rem;">
                <span style="font-size:1.45rem;font-weight:800;letter-spacing:-0.025em;">{proj_meta['project_name']}</span>
                &nbsp;<span class="el-pill">{src_badge} • {orig_nx}×{orig_ny}×{orig_nz} • {voxel_um} µm/vox</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_c2:
        if saved_subs:
            picked_s = st.selectbox(
                "Active Sub-Sample",
                options=saved_subs,
                index=saved_subs.index(active_sub),
                label_visibility="collapsed",
            )
            if picked_s != active_sub:
                proj_meta["active_sub"] = picked_s
                eng.save_project(proj_dir, proj_meta)
                st.rerun()

    # Verify strict 5-step locking gates for `active_sub`
    gates = eng.verify_project_gates(proj_dir, active_sub)
    if st.session_state["active_step"] > gates["max_unlocked"]:
        st.session_state["active_step"] = gates["max_unlocked"]
    cur_step = int(st.session_state["active_step"])

    # --- Horizontal 5-Step Pill Stepper ---
    step_titles = {
        1: "1. Import & Slicing",
        2: "2. Material",
        3: "3. Physics Sim",
        4: "4. Pore Network",
        5: "5. Summary & ParaView",
    }
    pill_cols = st.columns(5)
    for s_num in range(1, 6):
        is_unlocked = gates["unlocked"][s_num]
        is_done = gates["completed"][s_num]
        is_active = cur_step == s_num

        if not is_unlocked:
            lbl = f"🔒 {step_titles[s_num]}"
        elif is_done and not is_active:
            lbl = f"✓ {step_titles[s_num]}"
        else:
            lbl = step_titles[s_num]

        if pill_cols[s_num - 1].button(
            lbl,
            key=f"stepper_pill_{s_num}",
            type="primary" if is_active else "secondary",
            disabled=not is_unlocked,
            use_container_width=True,
        ):
            st.session_state["active_step"] = s_num
            st.rerun()

    # Subtle gate hint banner if future steps are still locked (pure HTML, no raw markdown ** or `)
    if gates["max_unlocked"] < 5:
        lock_reasons = {
            1: "Save a sliced sub-volume &amp; <code>Data_*.txt</code> in <b>Step 1</b> to unlock <b>Step 2 (Material)</b>.",
            2: "Run Porosity, PSD &amp; GSD analysis in <b>Step 2</b> to unlock <b>Step 3 (Physics Sim)</b>.",
            3: (
                f"Complete <b>all 3 physics solvers</b> in <b>Step 3</b> "
                f"(currently <b>{gates['solvers']['done_count']}/3 done</b>: "
                f"Resistivity {'✓' if gates['solvers']['resistivity'] else '○'}, "
                f"Elasticity {'✓' if gates['solvers']['elasticity'] else '○'}, "
                f"Permeability {'✓' if gates['solvers']['permeability'] else '○'}) "
                f"to unlock <b>Step 4 (Pore Network)</b>."
            ),
            4: "Extract the 3D Pore Network Model (<code>.vtk</code>) in <b>Step 4</b> to unlock <b>Step 5 (Summary &amp; ParaView)</b>.",
        }
        st.markdown(
            f'<div class="el-card-subtle">🔓 <b>Workflow Gate:</b> {lock_reasons[gates["max_unlocked"]]}</div>',
            unsafe_allow_html=True,
        )

    sub_meta = proj_meta.get("subsamples", {}).get(active_sub, {})

    # =======================================================================
    # STEP 1: IMPORT, DUAL-SYNCED SLICING, TELEMETRY & OCTAVE m3phase
    # =======================================================================
    if cur_step == 1:
        st.subheader("Step 1 — Universal Sub-Volume Slicing, Otsu & `m3phase` Encoding")

        data_folder = Path(proj_meta["data_folder"])
        input_type = proj_meta["input_type"]
        raw_dtype = proj_meta.get("raw_dtype", "uint8")
        bytes_per_vox = {"uint8": 1, "uint16": 2, "float32": 4}.get(raw_dtype, 1)

        # Validate data source
        seq_scan: dict[str, Any] = {}
        raw_prim_p: Path | None = None
        raw_sec_p: Path | None = None
        src_ok = False

        if input_type == "image_sequence":
            seq_scan = eng.scan_image_sequence_folder(data_folder, prefix_filter=proj_meta.get("seq_prefix", ""))
            src_ok = bool(seq_scan.get("valid"))
            if not src_ok:
                st.error(seq_scan.get("error", "Image sequence folder unavailable."))
        else:
            raw_prim_p = data_folder / proj_meta.get("primary_file", "")
            sec_nm = proj_meta.get("secondary_file", "")
            raw_sec_p = (data_folder / sec_nm) if sec_nm else None
            src_ok = raw_prim_p.is_file()
            if not src_ok:
                st.error(f"Primary `.raw` file not found: `{raw_prim_p}`")

        if src_ok:
            # --- Sub-Sample Name & Cube Lock Controls (safe for thin stacks like 608x582x3) ---
            min_orig_axis = max(1, min(orig_nx, orig_ny, orig_nz))
            is_thin_stack = min_orig_axis < 16

            cfg_c1, cfg_c2, cfg_c3, cfg_c4 = st.columns([1.5, 1.3, 1.0, 1.0])
            target_sub = cfg_c1.text_input("Sub-Sample Name", value=active_sub).strip() or "Sub_01"
            lock_cube = cfg_c2.checkbox(
                "🔒 Lock Cube (nx = ny = nz)",
                value=not is_thin_stack,
                key=f"lock_cube_{proj_meta['slug']}",
                help="Automatically unchecked for thin stacks (min axis < 16) so nx, ny, nz stay within stack bounds.",
            )
            voxel_um = float(cfg_c3.number_input("Voxel (µm)", 0.05, 200.0, voxel_um, 0.05))
            pore_is_zero = cfg_c4.checkbox("Dark / 0 = Pore", value=pore_is_zero)

            if is_thin_stack:
                st.caption(
                    f"Thin stack detected ({orig_nx}×{orig_ny}×{orig_nz}): slicing bounds automatically clamped to "
                    f"`1..{orig_nx}`, `1..{orig_ny}`, `1..{orig_nz}`."
                )

            # Quick Presets Bar (always strictly <= orig_nx, orig_ny, orig_nz)
            max_cube = min(512, min_orig_axis)
            qp1, qp2, qp3, qp4, qp5 = st.columns(5)
            if qp1.button("🎯 Center ROI", use_container_width=True):
                cur_nx = min(orig_nx, int(st.session_state.get("s1_nx", min(100, orig_nx))))
                cur_ny = cur_nx if lock_cube else min(orig_ny, int(st.session_state.get("s1_ny", min(100, orig_ny))))
                cur_nz = cur_nx if lock_cube else min(orig_nz, int(st.session_state.get("s1_nz", min(100, orig_nz))))
                set_synced_value("s1_x0", max(0, orig_nx - cur_nx) // 2)
                set_synced_value("s1_y0", max(0, orig_ny - cur_ny) // 2)
                set_synced_value("s1_z0", max(0, orig_nz - cur_nz) // 2)
                st.rerun()
            if qp2.button("📐 Origin (0, 0, 0)", use_container_width=True):
                set_synced_value("s1_x0", 0)
                set_synced_value("s1_y0", 0)
                set_synced_value("s1_z0", 0)
                st.rerun()
            if qp3.button("Preset Sub_01", use_container_width=True):
                nx_p = min(100, max_cube) if lock_cube else min(100, orig_nx)
                ny_p = min(100, max_cube) if lock_cube else min(100, orig_ny)
                nz_p = min(100, max_cube) if lock_cube else min(100, orig_nz)
                set_synced_value("s1_cube", min(100, max_cube))
                set_synced_value("s1_nx", nx_p)
                set_synced_value("s1_ny", ny_p)
                set_synced_value("s1_nz", nz_p)
                set_synced_value("s1_x0", min(100, max(0, orig_nx - nx_p)))
                set_synced_value("s1_y0", min(100, max(0, orig_ny - ny_p)))
                set_synced_value("s1_z0", min(450, max(0, orig_nz - nz_p)) if orig_nz >= 550 else max(0, orig_nz - nz_p) // 4)
                st.rerun()
            if qp4.button("Preset Mid (Sub_02)", use_container_width=True):
                nx_p = min(100, max_cube) if lock_cube else min(100, orig_nx)
                ny_p = min(100, max_cube) if lock_cube else min(100, orig_ny)
                nz_p = min(100, max_cube) if lock_cube else min(100, orig_nz)
                set_synced_value("s1_cube", min(100, max_cube))
                set_synced_value("s1_nx", nx_p)
                set_synced_value("s1_ny", ny_p)
                set_synced_value("s1_nz", nz_p)
                set_synced_value("s1_x0", max(0, orig_nx - nx_p) // 2)
                set_synced_value("s1_y0", max(0, orig_ny - ny_p) // 2)
                set_synced_value("s1_z0", max(0, orig_nz - nz_p) // 2)
                st.rerun()
            if qp5.button("Preset Upper (Sub_03)", use_container_width=True):
                nx_p = min(100, max_cube) if lock_cube else min(100, orig_nx)
                ny_p = min(100, max_cube) if lock_cube else min(100, orig_ny)
                nz_p = min(100, max_cube) if lock_cube else min(100, orig_nz)
                set_synced_value("s1_cube", min(100, max_cube))
                set_synced_value("s1_nx", nx_p)
                set_synced_value("s1_ny", ny_p)
                set_synced_value("s1_nz", nz_p)
                set_synced_value("s1_x0", int(max(0, orig_nx - nx_p) * 0.75))
                set_synced_value("s1_y0", int(max(0, orig_ny - ny_p) * 0.30))
                set_synced_value("s1_z0", int(max(0, orig_nz - nz_p) * 0.75))
                st.rerun()

            # --- Dual Synced Slider + Number Input for Sub-Volume Size (nx, ny, nz; min_val=1, max<=orig) ---
            st.markdown("<div style='margin-top:0.55rem;'></div>", unsafe_allow_html=True)
            if lock_cube:
                cube_val = synced_slider_number(
                    "Sub-Volume Cube Size N (nx = ny = nz)",
                    base_key="s1_cube",
                    min_val=1,
                    max_val=max_cube,
                    default_val=min(100, max_cube),
                    step=1,
                )
                sub_nx = sub_ny = sub_nz = cube_val
                st.session_state["s1_nx"] = cube_val
                st.session_state["s1_ny"] = cube_val
                st.session_state["s1_nz"] = cube_val
            else:
                sz_c1, sz_c2, sz_c3 = st.columns(3)
                with sz_c1:
                    sub_nx = synced_slider_number(
                        "Size nx (X voxels)",
                        base_key="s1_nx",
                        min_val=1,
                        max_val=min(512, orig_nx),
                        default_val=min(100, orig_nx),
                    )
                with sz_c2:
                    sub_ny = synced_slider_number(
                        "Size ny (Y voxels)",
                        base_key="s1_ny",
                        min_val=1,
                        max_val=min(512, orig_ny),
                        default_val=min(100, orig_ny),
                    )
                with sz_c3:
                    sub_nz = synced_slider_number(
                        "Size nz (Z slices)",
                        base_key="s1_nz",
                        min_val=1,
                        max_val=min(512, orig_nz),
                        default_val=min(100, orig_nz),
                    )

            # --- Dual Synced Slider + Number Input for Starting Coordinates (X0, Y0, Z0) ---
            max_x0 = max(0, orig_nx - sub_nx)
            max_y0 = max(0, orig_ny - sub_ny)
            max_z0 = max(0, orig_nz - sub_nz)

            co_c1, co_c2, co_c3 = st.columns(3)
            with co_c1:
                x0 = synced_slider_number(
                    "Start Coordinate X0",
                    base_key="s1_x0",
                    min_val=0,
                    max_val=max_x0,
                    default_val=max_x0 // 2,
                )
            with co_c2:
                y0 = synced_slider_number(
                    "Start Coordinate Y0",
                    base_key="s1_y0",
                    min_val=0,
                    max_val=max_y0,
                    default_val=max_y0 // 2,
                )
            with co_c3:
                z0 = synced_slider_number(
                    "Start Slice Z0",
                    base_key="s1_z0",
                    min_val=0,
                    max_val=max_z0,
                    default_val=max_z0 // 2,
                )

            # --- 4 Volume Telemetry Cards ---
            telem = eng.compute_volume_telemetry(
                orig_dims=(orig_nx, orig_ny, orig_nz),
                sub_dims=(sub_nx, sub_ny, sub_nz),
                origin=(x0, y0, z0),
                voxel_um=voxel_um,
                bytes_per_voxel=bytes_per_vox,
            )
            st.markdown(
                f"""
                <div class="el-telemetry-grid">
                    <div class="el-tcard">
                        <div class="el-tcard-label">Original Stack Dimensions</div>
                        <div class="el-tcard-val">{orig_nx} × {orig_ny} × {orig_nz}</div>
                        <div class="el-tcard-sub">
                            {telem['orig_mm'][0]:.2f} × {telem['orig_mm'][1]:.2f} × {telem['orig_mm'][2]:.2f} mm
                        </div>
                    </div>
                    <div class="el-tcard">
                        <div class="el-tcard-label">Sub-Sampling Box</div>
                        <div class="el-tcard-val">{sub_nx} × {sub_ny} × {sub_nz}</div>
                        <div class="el-tcard-sub">
                            {telem['sub_voxels']:,} voxels ({telem['sub_pct']:.3f}% of stack)
                        </div>
                    </div>
                    <div class="el-tcard">
                        <div class="el-tcard-label">Physical Sub-Volume</div>
                        <div class="el-tcard-val">{telem['sub_um'][0]:.1f} × {telem['sub_um'][1]:.1f} × {telem['sub_um'][2]:.1f} µm</div>
                        <div class="el-tcard-sub">
                            Z-Slices: {telem['z_range'][0]} .. {telem['z_range'][1]} (@ {voxel_um:.2f} µm)
                        </div>
                    </div>
                    <div class="el-tcard">
                        <div class="el-tcard-label">Memory Telemetry</div>
                        <div class="el-tcard-val">{telem['sub_ram_mb']:.2f} MB (Sub)</div>
                        <div class="el-tcard-sub">
                            Full Stack: {telem['orig_ram_mb']:.1f} MB • Solver ~{telem['solver_est_mb']:.0f} MB
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # --- Lazy Extraction for Live Preview ---
            gray_sub: np.ndarray | None = None
            ext_pore_mask: np.ndarray | None = None

            if input_type == "image_sequence":
                vol_prim = cached_crop_sequence(
                    seq_scan["folder"],
                    proj_meta.get("seq_prefix", ""),
                    seq_scan["n_files"],
                    x0,
                    y0,
                    z0,
                    sub_nx,
                    sub_ny,
                    sub_nz,
                )
                if proj_meta.get("seq_role", "Grayscale").startswith("Grayscale"):
                    gray_sub = vol_prim
                else:
                    ext_pore_mask = eng.to_pore_mask(vol_prim, pore_is_zero=pore_is_zero)
                    if len(seq_scan.get("sample_unique", [])) > 2:
                        gray_sub = vol_prim
            else:
                assert raw_prim_p is not None
                od_tup = (orig_nx, orig_ny, orig_nz)
                vol_prim = cached_crop_raw(
                    str(raw_prim_p),
                    raw_prim_p.stat().st_mtime,
                    x0,
                    y0,
                    z0,
                    sub_nx,
                    sub_ny,
                    sub_nz,
                    od_tup,
                    raw_dtype,
                )
                if raw_sec_p is not None and raw_sec_p.exists():
                    ext_pore_mask = eng.to_pore_mask(vol_prim, pore_is_zero=pore_is_zero)
                    gray_sub = cached_crop_raw(
                        str(raw_sec_p),
                        raw_sec_p.stat().st_mtime,
                        x0,
                        y0,
                        z0,
                        sub_nx,
                        sub_ny,
                        sub_nz,
                        od_tup,
                        raw_dtype,
                    )
                else:
                    if proj_meta.get("raw_single_role", "").startswith("Grayscale"):
                        gray_sub = vol_prim
                    else:
                        ext_pore_mask = eng.to_pore_mask(vol_prim, pore_is_zero=pore_is_zero)

            # Thresholding & m3phase Encoding Options
            otsu_t: int | None = None
            otsu_mask: np.ndarray | None = None
            phi_otsu: float | None = None
            active_thresh: int | None = None

            if gray_sub is not None:
                otsu_t = eng.compute_otsu_threshold(gray_sub)
                tc1, tc2, tc3 = st.columns([1.3, 1.4, 1.5])
                t_mode = tc1.radio("Grayscale Thresholding", ["Auto 3D Otsu", "Manual"], horizontal=True)
                if t_mode == "Manual":
                    active_thresh = int(tc2.slider("Threshold (0..255)", 1, 254, int(otsu_t)))
                else:
                    active_thresh = int(otsu_t)
                    tc2.caption(f"Computed 3D Otsu Threshold: **`T = {otsu_t}`**")
                otsu_mask = eng.to_pore_mask(gray_sub, pore_is_zero=pore_is_zero, threshold=active_thresh)
                phi_otsu = float(otsu_mask.mean()) * 100.0

                if ext_pore_mask is not None:
                    m_src = tc3.selectbox(
                        "Primary Binary Mask Source",
                        ["Pre-Segmented Binary Volume", "Otsu / Manual Grayscale Mask"],
                    )
                    pore_mask = ext_pore_mask if m_src.startswith("Pre-Segmented") else otsu_mask
                else:
                    pore_mask = otsu_mask
            else:
                assert ext_pore_mask is not None
                pore_mask = ext_pore_mask

            phi_bin = float(pore_mask.mean()) * 100.0

            # Octave `m3phase` Phase Encoding Configuration
            st.markdown("#### Octave `m3phase` & NIST Fortran Phase Encoding")
            m3c1, m3c2, m3c3 = st.columns([2.2, 1.0, 1.3])
            m3_options = [
                "2-Phase NIST Standard (1 = Matrix, 2 = Pore)",
                "2-Phase Inverted (1 = Pore, 2 = Matrix)",
                "3-Phase Morphological Rim / Cement (1 = Matrix, 2 = Rim, 3 = Pore)",
                "3-Phase Octave ms3phase.m BMP (0→1 Matrix, 255→2 Pore, 127/128→3 Fluid2)",
            ]
            if gray_sub is not None:
                m3_options.insert(3, "3-Phase Multi-Otsu Grayscale (1 = Matrix, 2 = Rim/Transition, 3 = Pore)")
            m3_label = m3c1.selectbox("Phase Encoding Convention", options=m3_options)
            m3_map = {
                "2-Phase NIST Standard (1 = Matrix, 2 = Pore)": "2phase_matrix1_pore2",
                "2-Phase Inverted (1 = Pore, 2 = Matrix)": "2phase_pore1_matrix2",
                "3-Phase Morphological Rim / Cement (1 = Matrix, 2 = Rim, 3 = Pore)": "3phase_morph_rim",
                "3-Phase Multi-Otsu Grayscale (1 = Matrix, 2 = Rim/Transition, 3 = Pore)": "3phase_multi_otsu",
                "3-Phase Octave ms3phase.m BMP (0→1 Matrix, 255→2 Pore, 127/128→3 Fluid2)": "3phase_octave_ms3phase",
            }
            m3_mode = m3_map[m3_label]
            rim_vox = 1
            custom_t12: tuple[int, int] | None = None
            if m3_mode == "3phase_morph_rim":
                rim_vox = int(m3c2.slider("Rim Thickness (vox)", 1, 5, 1))
            elif m3_mode == "3phase_multi_otsu" and gray_sub is not None:
                at1, at2 = eng.compute_multi_otsu_thresholds(gray_sub, classes=3)
                tr = m3c2.slider("Multi-Otsu (T1, T2)", 1, 254, (int(at1), int(at2)))
                custom_t12 = (int(tr[0]), int(tr[1]))

            export_4col = m3c3.checkbox("Also export 4-col (`i j k phase`)", value=False)

            phase_zyx, m3_stats = eng.build_m3phase_volume(
                pore_mask=pore_mask,
                mode=m3_mode,
                gray_vol=gray_sub,
                rim_voxels=rim_vox,
                pore_is_dark=pore_is_zero,
                custom_thresholds=custom_t12,
            )

            # Live Slice & Phase Fraction Preview (safe when sub_nz == 1)
            slice_idx = (
                0
                if sub_nz <= 1
                else st.slider("Local Preview Z-Slice", 0, sub_nz - 1, sub_nz // 2)
            )
            pm_cols = st.columns(m3_stats["nphase"] + 2)
            pm_cols[0].metric("Active Porosity (φ)", f"{phi_bin:.2f} %")
            pm_cols[1].metric("Phase Count", f"{m3_stats['nphase']}-Phase")
            for pid in range(1, m3_stats["nphase"] + 1):
                pm_cols[pid + 1].metric(
                    f"P{pid}: {m3_stats['legend'][pid]}",
                    f"{m3_stats['fractions_pct'][pid]:.2f} %",
                )

            panels: list[tuple[np.ndarray, str, str]] = []
            if gray_sub is not None:
                panels.append((gray_sub[slice_idx], f"Grayscale (Z={z0 + slice_idx})", "gray"))
            panels.append((pore_mask[slice_idx], f"Binary Mask (φ={phi_bin:.1f}%)", "binary_r"))
            panels.append((phase_zyx[slice_idx], f"m3phase Map ({m3_stats['nphase']}-Phase)", "viridis"))

            fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), dpi=135)
            ax_list = [axes] if len(panels) == 1 else list(axes)
            style_plot_axes(fig, ax_list)
            for ax, (im2d, ttl, cm) in zip(ax_list, panels):
                ax.imshow(im2d, cmap=cm)
                ax.set_title(ttl, fontsize=9.5, fontweight="bold")
                ax.axis("off")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            if st.button(
                f"Save Sub-Volume `{target_sub}` & Unlock Step 2 →",
                type="primary",
                use_container_width=True,
            ):
                with circular_loading_popup(
                    f"Saving Sub-Volume `{target_sub}`",
                    f"Exporting {sub_nx}×{sub_ny}×{sub_nz} volume to 01_subvolumes/ (Fortran F-order Data.txt, Palabos .dat) and 05_paraview/ (.vti)...",
                ):
                    proj_meta["voxel_um"] = voxel_um
                    proj_meta["pore_is_zero"] = pore_is_zero
                    eng.save_project(proj_dir, proj_meta)

                    eng.save_project_subvolume(
                        project_dir=proj_dir,
                        sub_name=target_sub,
                        pore_mask=pore_mask,
                        voxel_um=voxel_um,
                        gray_sub=gray_sub,
                        phase_zyx=phase_zyx,
                        nphase=m3_stats["nphase"],
                        extra_summary={
                            "x0": x0,
                            "y0": y0,
                            "z0": z0,
                            "otsu_threshold": active_thresh,
                            "porosity_otsu_pct": round(phi_otsu, 3) if phi_otsu is not None else None,
                            "m3phase_mode": m3_mode,
                            "m3phase_fractions_pct": m3_stats["fractions_pct"],
                        },
                    )
                    if export_4col:
                        eng.export_m3phase_txt(
                            phase_zyx,
                            d01 / f"Data_{target_sub}_4col_ijk.txt",
                            fmt="4col_ijk",
                        )

                    fig_s, ax_s = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), dpi=180)
                    ax_s_list = [ax_s] if len(panels) == 1 else list(ax_s)
                    for axs, (im2d, ttl, cm) in zip(ax_s_list, panels):
                        axs.imshow(im2d, cmap=cm)
                        axs.set_title(ttl, fontsize=9.5)
                        axs.axis("off")
                    fig_s.tight_layout()
                    fig_s.savefig(d01 / f"{target_sub}_segmentation.png", dpi=180)
                    plt.close(fig_s)

                trigger_completion_alarm(
                    f"Step 1 Complete — `{target_sub}` Saved",
                    f"Grid {sub_nx}×{sub_ny}×{sub_nz} (φ = {phi_bin:.2f}%, {m3_stats['nphase']}-Phase) saved. Step 2 (Material) is now unlocked!",
                )
                st.rerun()

        if gates["completed"][1]:
            render_project_pore_variation_widget("step1", proj_dir, active_sub)
            if st.button("Continue to Step 2: Material Analysis →", type="secondary", use_container_width=True):
                st.session_state["active_step"] = 2
                st.rerun()

    # =======================================================================
    # STEP 2: ROCK MATERIAL ANALYSIS (POROSITY, PERCOLATION, PSD & GSD)
    # =======================================================================
    elif cur_step == 2:
        st.subheader(f"Step 2 — Rock Material Analysis (`{active_sub}`)")
        render_project_pore_variation_widget("step2", proj_dir, active_sub)

        mask_p = d01 / f"{active_sub}_pore_mask.npy"
        sub_vox = float(sub_meta.get("voxel_um", voxel_um))

        if st.button(
            f"Run 3D Porosity, Percolation, PSD & GSD Analysis (`{active_sub}`)",
            type="primary",
            use_container_width=True,
        ):
            with circular_loading_popup(
                f"Analyzing Rock Microstructure — `{active_sub}`",
                "Computing total/effective/isolated porosity, 3-axis percolation, 3D EDT, and watershed PSD & GSD...",
            ):
                pmask = np.load(mask_p)
                mat = eng.analyze_material(pmask, voxel_um=sub_vox)

                np.save(d02 / f"{active_sub}_pore_labels.npy", mat["pore_labels"])
                np.save(d02 / f"{active_sub}_pore_edt.npy", mat["pore_edt"])
                eng.write_vti(
                    mat["pore_edt"] * sub_vox,
                    d05 / f"{active_sub}_pore_radius_map.vti",
                    voxel_um=sub_vox,
                    array_name="pore_radius_um",
                )

                pd.DataFrame({"pore_diameter_um": mat["pore_diams_um"]}).to_csv(
                    d02 / f"{active_sub}_psd.csv", index=False
                )
                pd.DataFrame({"grain_diameter_um": mat["grain_diams_um"]}).to_csv(
                    d02 / f"{active_sub}_gsd.csv", index=False
                )

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=170)
                style_plot_axes(fig, [ax1, ax2])
                bar_c1 = "#FACC15" if st.session_state["theme"] == "dark" else "#0F0F10"
                bar_c2 = "#38BDF8" if st.session_state["theme"] == "dark" else "#4B5563"
                if len(mat["pore_diams_um"]):
                    ax1.hist(mat["pore_diams_um"], bins=28, color=bar_c1, edgecolor="white", alpha=0.9)
                ax1.set_title(f"Pore Size Distribution ({active_sub})\nMean = {mat['psd_mean_um']} µm | Median = {mat['psd_median_um']} µm")
                ax1.set_xlabel("Equivalent Pore Diameter (µm)")
                ax1.set_ylabel("Pore Count")

                if len(mat["grain_diams_um"]):
                    ax2.hist(mat["grain_diams_um"], bins=28, color=bar_c2, edgecolor="white", alpha=0.9)
                ax2.set_title(f"Grain Size Distribution ({active_sub})\nMean = {mat['gsd_mean_um']} µm | Median = {mat['gsd_median_um']} µm")
                ax2.set_xlabel("Equivalent Grain Diameter (µm)")
                ax2.set_ylabel("Grain Count")
                fig.tight_layout()
                fig.savefig(d02 / f"{active_sub}_psd_gsd.png", dpi=180, facecolor=fig.get_facecolor())
                plt.close(fig)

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
                mat_scalars = {k: mat[k] for k in scalar_keys}
                (d02 / f"{active_sub}_material.json").write_text(
                    json.dumps(mat_scalars, indent=2), encoding="utf-8"
                )
                eng.update_project_subsample_metrics(proj_dir, active_sub, mat_scalars)

            trigger_completion_alarm(
                f"Step 2 Complete — Material Analysis `{active_sub}`",
                f"Total φ = {mat['porosity_total_pct']}%, Effective φ = {mat['porosity_eff_pct']}%, "
                f"Mean PSD = {mat['psd_mean_um']} µm. Step 3 (Physics Sim) is now unlocked!",
            )
            st.rerun()

        mat_json_p = d02 / f"{active_sub}_material.json"
        if mat_json_p.exists():
            m_res = json.loads(mat_json_p.read_text(encoding="utf-8"))
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Porosity", f"{m_res['porosity_total_pct']} %")
            c2.metric("Effective Porosity", f"{m_res['porosity_eff_pct']} %")
            c3.metric("Isolated Porosity", f"{m_res['porosity_iso_pct']} %")
            c4.metric("Mean Pore (PSD)", f"{m_res['psd_mean_um']} µm")
            c5.metric("Mean Grain (GSD)", f"{m_res['gsd_mean_um']} µm")

            pc1, pc2, pc3 = st.columns(3)
            pc1.metric("Percolation X-Axis", f"{m_res['porosity_perc_x_pct']} %")
            pc2.metric("Percolation Y-Axis", f"{m_res['porosity_perc_y_pct']} %")
            pc3.metric("Percolation Z-Axis", f"{m_res['porosity_perc_z_pct']} %")

            fig_p = d02 / f"{active_sub}_psd_gsd.png"
            if fig_p.exists():
                st.image(str(fig_p), use_container_width=True)

            if st.button("Continue to Step 3: Physics Simulations →", type="secondary", use_container_width=True):
                st.session_state["active_step"] = 3
                st.rerun()

    # =======================================================================
    # STEP 3: PHYSICS SIMULATIONS (ALL 3 SOLVERS REQUIRED TO UNLOCK STEP 4)
    # =======================================================================
    elif cur_step == 3:
        st.subheader(f"Step 3 — Physics Solvers (`{active_sub}`)")
        render_project_pore_variation_widget("step3", proj_dir, active_sub)

        mask_p = d01 / f"{active_sub}_pore_mask.npy"
        shape_zyx = np.load(mask_p, mmap_mode="r").shape
        nz_s, ny_s, nx_s = int(shape_zyx[0]), int(shape_zyx[1]), int(shape_zyx[2])
        sub_vox = float(sub_meta.get("voxel_um", voxel_um))
        saved_nphase = int(sub_meta.get("nphase", 2))
        phi_frac = (sub_meta.get("porosity_total_pct") or sub_meta.get("porosity_binary_pct") or 18.0) / 100.0
        data_txt = d01 / f"Data_{active_sub}.txt"
        pal_dat = d01 / f"{active_sub}_palabos.dat"

        # --- Clear 3-Solver Progress Checklist ---
        sol_st = gates["solvers"]
        chk1, chk2, chk3 = st.columns(3)
        for col_c, title_c, done_c in (
            (chk1, "1. Resistivity FEM (<code>amodel.f</code>)", sol_st["resistivity"]),
            (chk2, "2. Garboczi Elasticity (<code>elas3d_mpi.f</code>)", sol_st["elasticity"]),
            (chk3, "3. LBM Permeability (<code>Palabos 3D</code>)", sol_st["permeability"]),
        ):
            icon_c = "✅ Completed" if done_c else "⏳ Pending"
            pill_cls = "el-pill el-pill-done" if done_c else "el-pill"
            col_c.markdown(
                f"""
                <div class="el-tcard">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-weight:700;font-size:0.88rem;">{title_c}</span>
                        <span class="{pill_cls}">{icon_c}</span>
                    </div>
                    <div class="el-tcard-sub">Grid: {nx_s}×{ny_s}×{nz_s} • Active Phases: {saved_nphase}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        s_tab1, s_tab2, s_tab3 = st.tabs([
            f"{'✓ ' if sol_st['resistivity'] else ''}1. Resistivity (amodel.f)",
            f"{'✓ ' if sol_st['elasticity'] else ''}2. Garboczi Elasticity (elas3d_mpi.f)",
            f"{'✓ ' if sol_st['permeability'] else ''}3. Permeability (Palabos 3D)",
        ])

        # --- Solver 1: Resistivity ---
        with s_tab1:
            rc_mode = st.radio(
                "Electrical Phase Mode (`amodel.f`)",
                options=[2, 3],
                index=1 if saved_nphase == 3 else 0,
                format_func=lambda x: f"{x}-Phase Microstructure (nphase={x})",
                horizontal=True,
            )
            if rc_mode == 2:
                c1, c2, c3, c4 = st.columns(4)
                sig_p1 = c1.number_input("σ Phase 1 — Matrix (S/m)", value=0.0, format="%.6f")
                sig_p2 = c2.number_input("σ Phase 2 — Brine Pore (S/m)", value=1.0, format="%.4f")
                sig_p3 = 0.0
                e_kmax = int(c3.number_input("kmax (amodel)", 5, 300, 40))
                e_ldemb = int(c4.number_input("ldemb (amodel)", 10, 300, 50))
                ref_sigma = sig_p2
            else:
                c1, c2, c3, c4, c5 = st.columns(5)
                sig_p1 = c1.number_input("σ Phase 1 — Matrix (S/m)", value=0.0, format="%.6f")
                sig_p2 = c2.number_input("σ Phase 2 — Clay Rim (S/m)", value=0.05, format="%.4f")
                sig_p3 = c3.number_input("σ Phase 3 — Brine Pore (S/m)", value=1.0, format="%.4f")
                e_kmax = int(c4.number_input("kmax (amodel)", 5, 300, 40))
                e_ldemb = int(c5.number_input("ldemb (amodel)", 10, 300, 50))
                ref_sigma = sig_p3

            ec1, ec2, ec3 = st.columns(3)
            ex = ec1.number_input("Ex", value=1.0)
            ey = ec2.number_input("Ey", value=1.0)
            ez = ec3.number_input("Ez", value=1.0)

            run_dir_r = d03 / "resistivity" / active_sub
            if st.button("Auto-Edit `amodel.f`, Compile & Run", type="primary", use_container_width=True):
                active_amodel = amodel_tpl if amodel_tpl.is_file() else (BASE_DIR / "solvers" / "amodel.f")
                if not active_amodel.is_file():
                    st.error(f"Template `{active_amodel}` not found. Check Solver Settings in sidebar.")
                else:
                    run_dir_r.mkdir(parents=True, exist_ok=True)
                    with circular_loading_popup(
                        f"Running Resistivity FEM (`amodel.f`)",
                        f"Auto-patching {nx_s}×{ny_s}×{nz_s} grid (nphase={rc_mode}), compiling via gfortran, and solving...",
                    ):
                        in_name = data_txt.name
                        if rc_mode == 3 and saved_nphase < 3:
                            ph3, _ = eng.build_m3phase_volume(np.load(mask_p), mode="3phase_morph_rim", rim_voxels=1)
                            in_name = f"Data_{active_sub}_3phase.txt"
                            eng.export_m3phase_txt(ph3, run_dir_r / in_name, fmt="1col_fortran")
                        elif rc_mode == 2 and saved_nphase > 2:
                            in_name = f"Data_{active_sub}_2phase.txt"
                            eng.write_fortran_data_txt(np.load(mask_p), run_dir_r / in_name)
                        else:
                            shutil.copy2(data_txt, run_dir_r / in_name)

                        _, ch_r = eng.patch_amodel_fortran(
                            active_amodel,
                            run_dir_r / "amodel.f",
                            nx=nx_s,
                            ny=ny_s,
                            nz=nz_s,
                            input_file=in_name,
                            output_file="a.output.dat",
                            sigma_solid=sig_p1,
                            sigma_pore=sig_p2,
                            nphase=rc_mode,
                            sigma_phase3=sig_p3,
                            ex=ex,
                            ey=ey,
                            ez=ez,
                            kmax=e_kmax,
                            ldemb=e_ldemb,
                        )
                        rc1, out1 = eng.run_cmd(["gfortran", "-O2", "amodel.f", "-o", "amodel.exe"], run_dir_r)
                        parsed_r: dict[str, Any] = {}
                        out2 = ""
                        if rc1 == 0:
                            _, out2 = eng.run_cmd(["./amodel.exe"], run_dir_r)
                            if (run_dir_r / "a.output.dat").exists():
                                parsed_r = eng.parse_amodel_output(
                                    run_dir_r / "a.output.dat", sigma_pore=ref_sigma, porosity=phi_frac
                                )
                                (run_dir_r / "result.json").write_text(
                                    json.dumps(parsed_r, indent=2), encoding="utf-8"
                                )
                                eng.update_project_subsample_metrics(proj_dir, active_sub, parsed_r)

                    with st.expander("Audit Modified `amodel.f` Lines", expanded=False):
                        st.markdown("\n".join(f"- {c}" for c in ch_r))
                    if rc1 != 0:
                        st.error("`gfortran` compilation failed:")
                        st.code(out1)
                    else:
                        trigger_completion_alarm(
                            f"Resistivity Solver Complete (`{active_sub}`)",
                            f"σ_eff = {parsed_r.get('sigma_eff_S_m')} S/m | F = {parsed_r.get('formation_factor_F')} | m = {parsed_r.get('cementation_m')}",
                        )
                        st.rerun()

            res_json_p = run_dir_r / "result.json"
            if res_json_p.exists():
                rj = json.loads(res_json_p.read_text(encoding="utf-8"))
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Effective σ", f"{rj.get('sigma_eff_S_m')} S/m")
                m2.metric("Effective ρ", f"{rj.get('rho_eff_Ohm_m')} Ω·m")
                m3.metric("Formation Factor (F)", f"{rj.get('formation_factor_F')}")
                m4.metric("Archie Exponent (m)", f"{rj.get('cementation_m')}")

        # --- Solver 2: Garboczi Elasticity ---
        with s_tab2:
            preset_names = list(eng.GARBOCZI_PRESETS.keys()) + ["Custom Manual Moduli"]
            sel_preset = st.selectbox(
                "Garboczi Rock Physics Preset (`elas3d_mpi.f`)",
                options=preset_names,
                index=3 if saved_nphase == 3 else 0,
            )
            if sel_preset != "Custom Manual Moduli":
                pinfo = eng.GARBOCZI_PRESETS[sel_preset]
                st.caption(pinfo["description"])
                el_nphase = int(pinfo["nphase"])
                def_phases = pinfo["phases"]
            else:
                el_nphase = int(
                    st.radio("Number of Elastic Phases (`nphase`)", [2, 3], index=1 if saved_nphase == 3 else 0, horizontal=True)
                )
                def_phases = [
                    {"name": "Phase 1 (Matrix)", "K_GPa": 37.0, "G_GPa": 44.0, "rho_kgm3": 2650.0},
                    {"name": "Phase 2 (Rim / Fluid)", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
                    {"name": "Phase 3 (Pore Fluid)", "K_GPa": 2.2, "G_GPa": 0.0, "rho_kgm3": 1000.0},
                ][:el_nphase]

            mod_inputs: list[tuple[float, float]] = []
            rho_inputs: list[float] = []
            for ip in range(el_nphase):
                dp = def_phases[ip]
                pc1, pc2, pc3 = st.columns(3)
                kv = float(
                    pc1.number_input(
                        f"K — {dp['name']} (GPa)", 0.0, 500.0, float(dp["K_GPa"]), 0.5, key=f"gk_{sel_preset}_{el_nphase}_{ip}"
                    )
                )
                gv = float(
                    pc2.number_input(
                        f"G — {dp['name']} (GPa)", 0.0, 500.0, float(dp["G_GPa"]), 0.5, key=f"gg_{sel_preset}_{el_nphase}_{ip}"
                    )
                )
                rv = float(
                    pc3.number_input(
                        f"ρ — {dp['name']} (kg/m³)", 0.0, 8000.0, float(dp["rho_kgm3"]), 10.0, key=f"gr_{sel_preset}_{el_nphase}_{ip}"
                    )
                )
                mod_inputs.append((kv, gv))
                rho_inputs.append(rv)

            ec1, ec2, ec3 = st.columns(3)
            el_kmax = int(ec1.number_input("kmax (elas3d)", 5, 200, 20))
            el_ldemb = int(ec2.number_input("ldemb (elas3d)", 10, 300, 50))
            auto_rim = 1
            if el_nphase == 3 and saved_nphase < 3:
                auto_rim = int(ec3.number_input("Auto 3-Phase Rim (vox)", 1, 5, 1))

            run_dir_e = d03 / "elasticity" / active_sub
            if st.button(
                f"Auto-Edit Garboczi `elas3d_mpi.f` ({nx_s}×{ny_s}×{nz_s}), Compile MPI & Run",
                type="primary",
                use_container_width=True,
            ):
                active_elas = elas3d_tpl if elas3d_tpl.is_file() else (BASE_DIR / "solvers" / "elas3d_mpi.f")
                mpi_fc = shutil.which("mpif90") or shutil.which("mpifort") or "mpif90"
                if not active_elas.is_file():
                    st.error(f"Template `{active_elas}` not found. Check Solver Settings in sidebar.")
                else:
                    run_dir_e.mkdir(parents=True, exist_ok=True)
                    eff_np = min(n_cores, max(1, nz_s // 2))
                    with circular_loading_popup(
                        f"Running Garboczi Elasticity MPI (`elas3d_mpi.f`)",
                        f"Grid {nx_s}×{ny_s}×{nz_s} ({el_nphase}-Phase) | {Path(mpi_fc).name} & mpirun -np {eff_np}...",
                    ):
                        in_name = data_txt.name
                        if el_nphase == 3 and saved_nphase < 3:
                            ph3, _ = eng.build_m3phase_volume(np.load(mask_p), mode="3phase_morph_rim", rim_voxels=auto_rim)
                            in_name = f"Data_{active_sub}_3phase.txt"
                            eng.export_m3phase_txt(ph3, run_dir_e / in_name, fmt="1col_fortran")
                        elif el_nphase == 2 and saved_nphase > 2:
                            in_name = f"Data_{active_sub}_2phase.txt"
                            eng.write_fortran_data_txt(np.load(mask_p), run_dir_e / in_name)
                        else:
                            shutil.copy2(data_txt, run_dir_e / in_name)

                        _, ch_e = eng.patch_elas3d_fortran(
                            active_elas,
                            run_dir_e / "elas3d_mpi.f",
                            nx=nx_s,
                            ny=ny_s,
                            nz=nz_s,
                            input_file=in_name,
                            output_file="elas_output.out",
                            nphase=el_nphase,
                            phase_moduli=mod_inputs,
                            kmax=el_kmax,
                            ldemb=el_ldemb,
                        )
                        rc1, out1 = eng.run_cmd(
                            [mpi_fc, "-O2", "-fallow-argument-mismatch", "elas3d_mpi.f", "-o", "elas3d.exe"],
                            run_dir_e,
                        )
                        parsed_e: dict[str, Any] = {}
                        if rc1 == 0:
                            if (run_dir_e / "elas_output.out").exists():
                                (run_dir_e / "elas_output.out").unlink()
                            eng.run_cmd(["mpirun", "--oversubscribe", "-np", str(eff_np), "./elas3d.exe"], run_dir_e)
                            if (run_dir_e / "elas_output.out").exists():
                                parsed_e = eng.parse_elas3d_output(
                                    run_dir_e / "elas_output.out",
                                    porosity=phi_frac,
                                    rho_solid_kgm3=rho_inputs[0],
                                    rho_fluid_kgm3=rho_inputs[-1],
                                    phase_densities_kgm3=rho_inputs,
                                )
                                parsed_e["elas_preset"] = sel_preset
                                parsed_e["elas_nphase"] = el_nphase
                                (run_dir_e / "result.json").write_text(
                                    json.dumps(parsed_e, indent=2), encoding="utf-8"
                                )
                                eng.update_project_subsample_metrics(proj_dir, active_sub, parsed_e)

                    with st.expander("Audit Modified `elas3d_mpi.f` Lines", expanded=False):
                        st.markdown("\n".join(f"- {c}" for c in ch_e))
                    if rc1 != 0:
                        st.error(f"`{Path(mpi_fc).name}` compilation failed:")
                        st.code(out1)
                    elif parsed_e.get("K_GPa") is not None:
                        trigger_completion_alarm(
                            f"Garboczi Elasticity Complete (`{active_sub}`)",
                            f"K = {parsed_e.get('K_GPa')} GPa, G = {parsed_e.get('G_GPa')} GPa | "
                            f"Vp = {parsed_e.get('Vp_m_s')} m/s, Vs = {parsed_e.get('Vs_m_s')} m/s.",
                        )
                        st.rerun()

            el_json_p = run_dir_e / "result.json"
            if el_json_p.exists():
                ej = json.loads(el_json_p.read_text(encoding="utf-8"))
                e1, e2, e3, e4, e5, e6 = st.columns(6)
                e1.metric("Bulk (K)", f"{ej.get('K_GPa')} GPa")
                e2.metric("Shear (G)", f"{ej.get('G_GPa')} GPa")
                e3.metric("Young (E)", f"{ej.get('E_GPa')} GPa")
                e4.metric("Poisson (ν)", f"{ej.get('nu')}")
                e5.metric("Vp", f"{ej.get('Vp_m_s')} m/s")
                e6.metric("Vs", f"{ej.get('Vs_m_s')} m/s")

        # --- Solver 3: Palabos LBM Permeability ---
        with s_tab3:
            delta_p = st.number_input("Lattice Pressure Gradient (`Delta P`)", value=0.00005, format="%.6f")
            run_dir_p = d03 / "permeability" / active_sub
            if st.button(
                f"Run Palabos 3D LBM Permeability ({nx_s}×{ny_s}×{nz_s}) & Export Velocity `.vti`",
                type="primary",
                use_container_width=True,
            ):
                active_palabos = palabos_bin if (palabos_bin and palabos_bin.is_file()) else None
                if active_palabos is None:
                    detected_now = eng.auto_detect_palabos(BASE_DIR)
                    active_palabos = Path(detected_now) if detected_now else None
                if active_palabos is None or not active_palabos.is_file():
                    st.error("Palabos binary `permeability` not found. Open **⚙️ Solver Settings** to browse or auto-detect it.")
                else:
                    run_dir_p.mkdir(parents=True, exist_ok=True)
                    tmp_p = run_dir_p / "tmp"
                    tmp_p.mkdir(exist_ok=True)
                    if not pal_dat.exists():
                        eng.write_palabos_dat(np.load(mask_p), pal_dat)
                    shutil.copy2(pal_dat, run_dir_p / pal_dat.name)
                    cmd_p = [
                        "mpirun",
                        "--oversubscribe",
                        "-np",
                        str(n_cores),
                        str(active_palabos),
                        pal_dat.name,
                        "tmp/",
                        str(nx_s),
                        str(ny_s),
                        str(nz_s),
                        f"{delta_p:.8f}",
                    ]
                    with circular_loading_popup(
                        f"Running Palabos 3D Lattice Boltzmann Permeability",
                        f"Simulating D3Q19 flow across {nx_s}×{ny_s}×{nz_s} lattice on {n_cores} MPI ranks...",
                    ):
                        _, out_p = eng.run_cmd(cmd_p, run_dir_p)
                        (run_dir_p / "palabos_log.txt").write_text(out_p, encoding="utf-8")
                        parsed_p = eng.parse_palabos_log(out_p, voxel_um=sub_vox)
                        (run_dir_p / "result.json").write_text(
                            json.dumps(parsed_p, indent=2), encoding="utf-8"
                        )
                        eng.update_project_subsample_metrics(proj_dir, active_sub, parsed_p)

                        copied_vti = []
                        for vf in tmp_p.glob("*.vti"):
                            dst_v = d05 / f"{active_sub}_palabos_{vf.name}"
                            shutil.copy2(vf, dst_v)
                            copied_vti.append(dst_v.name)

                    trigger_completion_alarm(
                        f"Palabos Permeability Complete (`{active_sub}`)",
                        f"Permeability k = {parsed_p.get('k_mD')} mD ({len(copied_vti)} velocity .vti file(s) copied to 05_paraview/).",
                    )
                    st.rerun()

            perm_json_p = run_dir_p / "result.json"
            if perm_json_p.exists():
                pj = json.loads(perm_json_p.read_text(encoding="utf-8"))
                p1, p2, p3 = st.columns(3)
                p1.metric("Permeability (k)", f"{pj.get('k_mD')} mD")
                p2.metric("Permeability (Darcy)", f"{pj.get('k_Darcy')} D")
                p3.metric("Lattice k_LB", f"{pj.get('k_LB_lu2')} lu²")

        if gates["completed"][3]:
            st.success("All 3 Physics Solvers (3/3) completed! Step 4 (Pore Network) is unlocked.")
            if st.button("Continue to Step 4: Pore Network Modeling →", type="secondary", use_container_width=True):
                st.session_state["active_step"] = 4
                st.rerun()

    # =======================================================================
    # STEP 4: PORE NETWORK MODEL (PNM) & PARAVIEW .VTK EXPORT
    # =======================================================================
    elif cur_step == 4:
        st.subheader(f"Step 4 — Pore Network Modeling & ParaView `.vtk` Export (`{active_sub}`)")
        render_project_pore_variation_widget("step4", proj_dir, active_sub)

        mask_p = d01 / f"{active_sub}_pore_mask.npy"
        sub_vox = float(sub_meta.get("voxel_um", voxel_um))

        if st.button(
            f"Extract 3D Pore Network Model & Export `.vtk` (`{active_sub}`)",
            type="primary",
            use_container_width=True,
        ):
            with circular_loading_popup(
                f"Extracting 3D Pore Network Model — `{active_sub}`",
                "Computing pore bodies, throat radii, coordination numbers (Z), tortuosity, and writing Legacy VTK PolyData...",
            ):
                pmask = np.load(mask_p)
                pl_p = d02 / f"{active_sub}_pore_labels.npy"
                pe_p = d02 / f"{active_sub}_pore_edt.npy"
                pl = np.load(pl_p) if pl_p.exists() else None
                pe = np.load(pe_p) if pe_p.exists() else None

                pnm = eng.extract_pnm(pmask, voxel_um=sub_vox, pore_labels=pl, pore_edt=pe)
                vtk_out = eng.write_pnm_vtk(
                    pnm["pore_coords_um"],
                    pnm["pore_radii_um"],
                    pnm["pore_coord_num"],
                    pnm["throat_conns"],
                    pnm["throat_radii_um"],
                    d05 / f"{active_sub}_pnm_network.vtk",
                )

                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=170)
                style_plot_axes(fig, [ax1, ax2])
                c_bar1 = "#FACC15" if st.session_state["theme"] == "dark" else "#0F0F10"
                c_bar2 = "#10B981" if st.session_state["theme"] == "dark" else "#047857"
                if len(pnm["pore_coord_num"]):
                    ax1.hist(
                        pnm["pore_coord_num"],
                        bins=range(0, int(pnm["max_coord_num"]) + 2),
                        color=c_bar1,
                        edgecolor="white",
                        align="left",
                    )
                ax1.set_title(f"Coordination Number ({active_sub})\nMean Z = {pnm['mean_coord_num']}")
                ax1.set_xlabel("Coordination Number (Z)")
                ax1.set_ylabel("Pore Count")

                if len(pnm["throat_radii_um"]):
                    ax2.hist(pnm["throat_radii_um"], bins=25, color=c_bar2, edgecolor="white")
                ax2.set_title(f"Throat Radius Distribution ({active_sub})\nMean r_t = {pnm['mean_throat_radius_um']} µm")
                ax2.set_xlabel("Throat Radius (µm)")
                ax2.set_ylabel("Throat Count")
                fig.tight_layout()
                fig.savefig(d04 / f"{active_sub}_pnm_plots.png", dpi=180, facecolor=fig.get_facecolor())
                plt.close(fig)

                pnm_scalars = {
                    "pnm_n_pores": pnm["n_pores"],
                    "pnm_n_throats": pnm["n_throats"],
                    "pnm_mean_coord_num": pnm["mean_coord_num"],
                    "pnm_mean_pore_radius_um": pnm["mean_pore_radius_um"],
                    "pnm_mean_throat_radius_um": pnm["mean_throat_radius_um"],
                    "pnm_tortuosity_est": pnm["tortuosity_est"],
                }
                (d04 / f"{active_sub}_pnm.json").write_text(
                    json.dumps(pnm_scalars, indent=2), encoding="utf-8"
                )
                eng.update_project_subsample_metrics(proj_dir, active_sub, pnm_scalars)

            trigger_completion_alarm(
                f"Step 4 Complete — PNM Extracted (`{active_sub}`)",
                f"Pores = {pnm['n_pores']}, Throats = {pnm['n_throats']}, Mean Z = {pnm['mean_coord_num']} | "
                f"Saved `{vtk_out.name}` in 05_paraview/. Step 5 is now unlocked!",
            )
            st.rerun()

        pnm_json_p = d04 / f"{active_sub}_pnm.json"
        if pnm_json_p.exists():
            pnm_r = json.loads(pnm_json_p.read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Pore Bodies", pnm_r["pnm_n_pores"])
            c2.metric("Pore Throats", pnm_r["pnm_n_throats"])
            c3.metric("Mean Coordination (Z)", pnm_r["pnm_mean_coord_num"])
            c4.metric("Geometric Tortuosity", pnm_r["pnm_tortuosity_est"])

            pnm_img = d04 / f"{active_sub}_pnm_plots.png"
            if pnm_img.exists():
                st.image(str(pnm_img), use_container_width=True)

            if st.button("Continue to Step 5: Summary & ParaView Exporter →", type="secondary", use_container_width=True):
                st.session_state["active_step"] = 5
                st.rerun()

    # =======================================================================
    # STEP 5: CONSOLIDATED SUMMARY & PARAVIEW .VTI CONVERTER
    # =======================================================================
    elif cur_step == 5:
        if not proj_meta.get("step5_visited"):
            proj_meta["step5_visited"] = True
            eng.save_project(proj_dir, proj_meta)

        st.subheader(f"Step 5 — Multi-Sample Summary & ParaView Hub (`{proj_meta['project_name']}`)")

        rows = list(proj_meta.get("subsamples", {}).values())
        if rows:
            df = pd.DataFrame(rows)
            pref = [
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
            cols_ord = [c for c in pref if c in df.columns] + [c for c in df.columns if c not in pref]
            df = df[cols_ord]
            st.dataframe(df, use_container_width=True)

            csv_path = d05 / "project_summary.csv"
            df.to_csv(csv_path, index=False)
            st.download_button(
                "📥 Download Project Summary Table (CSV)",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name=f"{proj_meta['slug']}_DRP_Summary.csv",
                mime="text/csv",
                type="primary",
            )

        st.divider()
        st.markdown("#### Ready-to-Open ParaView Files (`05_paraview/`)")
        pv_files = sorted([f for f in d05.iterdir() if f.is_file()], key=eng.natural_sort_key)
        if pv_files:
            st.markdown(
                f'<div class="el-card-subtle">Folder Path: <code>{d05}</code><br>'
                + " &nbsp;•&nbsp; ".join(f"<code>{f.name}</code>" for f in pv_files)
                + "</div>",
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("#### Standalone Matrix → ParaView `.vti` Converter (Cubic & Non-Cubic)")
        def_nx = int(sub_meta.get("nx", 100))
        def_ny = int(sub_meta.get("ny", 100))
        def_nz = int(sub_meta.get("nz", 100))
        conv_src = st.text_input("Source File (`.npy`, 1-col Fortran `.txt`, or 4-col `i j k phase` `.txt`)", value=str(d01 / f"Data_{active_sub}.txt"))
        cc1, cc2, cc3, cc4, cc5 = st.columns(5)
        cnx = int(cc1.number_input("nx", 4, 2048, def_nx))
        cny = int(cc2.number_input("ny", 4, 2048, def_ny))
        cnz = int(cc3.number_input("nz", 4, 2048, def_nz))
        cdx = float(cc4.number_input("Voxel (µm)", 0.05, 200.0, float(sub_meta.get("voxel_um", voxel_um))))
        cout = cc5.text_input("Output `.vti` Filename", value=f"{active_sub}_custom.vti")

        if st.button("Convert to ParaView `.vti`", type="primary", use_container_width=True):
            sp = Path(eng.windows_to_wsl_path(conv_src))
            if not sp.exists():
                st.error(f"Source file not found: `{sp}`")
            else:
                try:
                    with circular_loading_popup(
                        "Converting 3D Matrix to ParaView (.vti)",
                        f"Encoding `{sp.name}` ({cnx}×{cny}×{cnz}) into `05_paraview/{cout}`...",
                    ):
                        vol = eng.load_txt_or_npy_volume(sp, nx=cnx, ny=cny, nz=cnz)
                        out_vti = d05 / cout
                        eng.write_vti(vol, out_vti, voxel_um=cdx, array_name="rock_phase")
                    trigger_completion_alarm(
                        "ParaView `.vti` Export Complete",
                        f"Saved `{out_vti}` ({vol.shape[2]}×{vol.shape[1]}×{vol.shape[0]}).",
                    )
                except Exception as exc:
                    st.error(f"Conversion error: {exc}")


# ---------------------------------------------------------------------------
# Open Centered Completion Modal (@st.dialog) with Continuous Beep-Beep Alarm
# ---------------------------------------------------------------------------
maybe_open_completion_modal()

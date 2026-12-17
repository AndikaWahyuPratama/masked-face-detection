"""Aplikasi Web Streamlit: Enterprise Smart Face Attendance & Mask Sentinel System
Pengembang: Lukman & Andika
Proyek: Tugas Besar Deep Learning - Masked Face Detection (MFD)
Arsitektur: YOLOv8 (Ultralytics) + FaceNet InceptionResnetV1 (CUDA Accelerated)
Desain UI: Modern SaaS Studio - Clean, Lightweight, High-Contrast & Responsive
"""

import os
import sys
import json
import time
import html
import base64
from typing import Optional
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import torch
import streamlit as st

# Setup direktori root proyek
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from attendance_web import db_manager
from attendance_web.face_engine import FaceEngine, DEFAULT_DISTANCE_THRESHOLD, MASKED_EXTRA_TOLERANCE, MASKED_MAX_THRESHOLD

# ==============================================================================
# 1. KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Sentinel AI - Smart Attendance System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inisialisasi Database SQLite
db_manager.init_db()

# Cache FaceEngine agar hanya dimuat 1 kali ke GPU
@st.cache_resource(show_spinner="Menghubungkan Pipeline AI ke GPU CUDA...")
def get_face_engine():
    return FaceEngine()

face_engine = get_face_engine()

if "streaming" not in st.session_state:
    st.session_state.streaming = False
if "attendance_cooldown" not in st.session_state:
    st.session_state.attendance_cooldown = {}
if "camera_index" not in st.session_state:
    st.session_state.camera_index = None
if "camera_name" not in st.session_state:
    st.session_state.camera_name = ""

# Label sumber masukan stream
SRC_DEMO = "Video Demo Bawaan (0.avi)"
SRC_UPLOAD = "Upload File Video Sendiri (.mp4, .avi)"
SRC_CAMERA = "Live Kamera (Webcam)"

# ==============================================================================
# 1a. PENGATURAN TERSIMPAN (settings.json)
# ==============================================================================
SETTINGS_PATH = Path(__file__).resolve().parent / "settings.json"
DEFAULT_SETTINGS = {
    "conf_threshold": 0.25,     # Confidence deteksi masker YOLOv8
    "distance_threshold": DEFAULT_DISTANCE_THRESHOLD,  # Batas jarak FaceNet wajah tanpa masker (0.72)
    "cooldown_minutes": 5,      # Jeda presensi per orang
    "stream_source": None,      # Sumber stream terakhir di Live Monitoring
    "camera_name": None,        # Nama kamera terakhir yang dipakai
    "settings_version": 2,      # v2: skala toleransi jarak dikalibrasi ulang (default 0.48 -> 0.72)
}
SETTING_LIMITS = {
    "conf_threshold": (0.10, 0.90),
    "distance_threshold": (0.40, 1.00),
    "cooldown_minutes": (1, 60),
}


def load_settings() -> dict:
    """Baca settings.json; nilai rusak/di luar batas otomatis dikembalikan ke default."""
    data = dict(DEFAULT_SETTINGS)
    try:
        if SETTINGS_PATH.exists():
            raw = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k in DEFAULT_SETTINGS:
                    if k in raw:
                        data[k] = raw[k]
            if isinstance(raw, dict) and int(raw.get("settings_version", 1) or 1) < 2:
                # Migrasi v1 -> v2: batas jarak lama (0.48) terlalu ketat untuk skala baru
                data["distance_threshold"] = DEFAULT_SETTINGS["distance_threshold"]
                data["settings_version"] = 2
                try:
                    SETTINGS_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
                    print("[Settings] settings.json dimigrasi ke v2 (toleransi jarak -> "
                          f"{DEFAULT_SETTINGS['distance_threshold']})")
                except Exception:
                    pass
    except Exception as e:
        print(f"[Settings] Gagal membaca {SETTINGS_PATH.name}, memakai default: {e}")
    data["settings_version"] = 2
    for k, (lo, hi) in SETTING_LIMITS.items():
        try:
            v = float(data[k])
            if not (lo <= v <= hi):
                v = DEFAULT_SETTINGS[k]
        except (TypeError, ValueError):
            v = DEFAULT_SETTINGS[k]
        data[k] = int(round(v)) if k == "cooldown_minutes" else round(float(v), 2)
    for k in ("stream_source", "camera_name"):
        if data[k] is not None and not isinstance(data[k], str):
            data[k] = None
    return data


def save_settings(updates: dict) -> bool:
    """Gabungkan perubahan ke settings.json (penulisan atomik agar file tidak korup)."""
    try:
        data = load_settings()
        data.update(updates)
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, SETTINGS_PATH)
        st.session_state.settings_saved_at = datetime.now().strftime("%H:%M:%S")
        return True
    except Exception as e:
        print(f"[Settings] Gagal menyimpan: {e}")
        st.session_state.settings_save_error = str(e)
        return False


def _persist_ai_settings():
    save_settings({
        "conf_threshold": round(float(st.session_state.set_conf), 2),
        "distance_threshold": round(float(st.session_state.set_dist), 2),
        "cooldown_minutes": int(st.session_state.set_cooldown),
    })


def _reset_ai_settings():
    st.session_state.set_conf = DEFAULT_SETTINGS["conf_threshold"]
    st.session_state.set_dist = DEFAULT_SETTINGS["distance_threshold"]
    st.session_state.set_cooldown = DEFAULT_SETTINGS["cooldown_minutes"]
    _persist_ai_settings()


def _persist_stream_source():
    save_settings({"stream_source": st.session_state.get("live_source")})


# Muat pengaturan sekali per sesi browser
if "settings_loaded" not in st.session_state:
    _saved = load_settings()
    st.session_state.set_conf = _saved["conf_threshold"]
    st.session_state.set_dist = _saved["distance_threshold"]
    st.session_state.set_cooldown = _saved["cooldown_minutes"]
    st.session_state.saved_stream_source = _saved["stream_source"]
    st.session_state.saved_camera_name = _saved["camera_name"]
    st.session_state.settings_loaded = True

# ==============================================================================
# 1b. UTILITAS KAMERA (DETEKSI & PEMILIHAN MULTI-KAMERA)
# ==============================================================================
IS_WINDOWS = os.name == "nt"
MAX_CAMERA_PROBE = 6  # Jumlah indeks kamera yang dicek jika nama perangkat tidak tersedia


def get_camera_names() -> list:
    """Ambil nama kamera dari DirectShow (Windows). Urutannya sama dengan indeks OpenCV CAP_DSHOW.
    Butuh paket opsional `pygrabber`; jika tidak ada, kembalikan list kosong."""
    if not IS_WINDOWS:
        return []
    try:
        # Script Streamlit berjalan di thread terpisah, jadi COM harus diinisialisasi di thread ini
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        from pygrabber.dshow_graph import FilterGraph
        return [str(n) for n in FilterGraph().get_input_devices()]
    except Exception:
        return []


def open_camera(index: int):
    """Buka kamera berdasarkan indeks. Di Windows pakai DirectShow dulu (lebih cepat & urutannya
    konsisten dengan nama perangkat), lalu fallback ke backend default OpenCV."""
    if IS_WINDOWS:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def scan_cameras() -> list:
    """Kembalikan daftar kamera yang tersedia: [{"index": int, "name": str}, ...]."""
    names = get_camera_names()
    if names:
        # Nama perangkat tersedia: tidak perlu membuka kamera satu per satu
        return [{"index": i, "name": n} for i, n in enumerate(names)]

    cameras = []
    for i in range(MAX_CAMERA_PROBE):
        cap = None
        try:
            cap = open_camera(i)
            if cap.isOpened():
                ok = False
                for _ in range(3):  # beberapa kamera butuh pemanasan
                    ret, _frame = cap.read()
                    if ret:
                        ok = True
                        break
                if ok:
                    cameras.append({"index": i, "name": f"Kamera {len(cameras) + 1}"})
        except Exception:
            pass
        finally:
            if cap is not None:
                cap.release()
    return cameras


def list_cameras_cached(force: bool = False) -> list:
    """Daftar kamera disimpan di session agar tidak memindai ulang setiap rerun."""
    if force or "camera_list" not in st.session_state:
        st.session_state.camera_list = scan_cameras()
    return st.session_state.camera_list


# ==============================================================================
# 1c. UTILITAS TAMPILAN (UI HELPERS)
# ==============================================================================
HAS_CUDA = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if HAS_CUDA else "CPU (tanpa GPU CUDA)"


def esc(text) -> str:
    """Escape teks untuk disisipkan ke HTML."""
    return html.escape(str(text if text is not None else ""))


def page_header(icon: str, title: str, subtitle: str, pills: str = ""):
    st.markdown(f"""
    <div class="page-hero">
        <div class="page-hero-left">
            <div class="page-hero-icon">{icon}</div>
            <div style="min-width:0;">
                <div class="page-hero-title">{title}</div>
                <div class="page-hero-sub">{subtitle}</div>
            </div>
        </div>
        <div class="page-hero-right">{pills}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(num, title: str, sub: str = ""):
    num_html = f'<span class="section-num">{num}</span>' if num else ""
    sub_html = f'<div class="section-title-sub">{sub}</div>' if sub else ""
    st.markdown(
        f'<div class="section-title">{num_html}<div><div class="section-title-text">{title}</div>{sub_html}</div></div>',
        unsafe_allow_html=True,
    )


def hw_pill() -> str:
    if HAS_CUDA:
        return f'<span class="pill pill-green"><span class="pill-dot"></span>GPU CUDA • {esc(GPU_NAME)}</span>'
    return '<span class="pill pill-amber"><span class="pill-dot"></span>Mode CPU</span>'


@st.cache_data(show_spinner=False, max_entries=2000)
def _thumb_data_uri(path_str: str, mtime: float, size: int) -> Optional[str]:
    img = cv2.imread(path_str)
    if img is None:
        return None
    h, w = img.shape[:2]
    side = min(h, w)
    img = img[(h - side) // 2:(h - side) // 2 + side, (w - side) // 2:(w - side) // 2 + side]
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def thumb_data_uri(path, size: int = 96, fallback_dir: Optional[Path] = None) -> Optional[str]:
    """Thumbnail persegi dalam bentuk data URI (untuk kartu HTML & tabel)."""
    if not path:
        return None
    p = Path(str(path))
    if not p.exists() and fallback_dir is not None:
        p = fallback_dir / Path(str(path).replace("\\", "/")).name
    if not p.exists():
        return None
    try:
        return _thumb_data_uri(str(p), p.stat().st_mtime, size)
    except Exception:
        return None


def safe_filename(text: str) -> str:
    cleaned = "".join(c for c in str(text) if c.isalnum() or c in (" ", "_", "-")).strip()
    return cleaned.replace(" ", "_") or "anggota"


def camera_label(cam: dict) -> str:
    return f"{cam['name']}  (index {cam['index']})"


def _start_camera_stream(cam: dict):
    st.session_state.camera_index = cam["index"]
    st.session_state.camera_name = cam["name"]
    st.session_state.streaming = True
    if cam["name"] != st.session_state.get("saved_camera_name"):
        st.session_state.saved_camera_name = cam["name"]
        save_settings({"camera_name": cam["name"]})


@st.dialog("Pilih Kamera")
def camera_picker_dialog(cameras: list):
    st.write(f"Terdeteksi **{len(cameras)} kamera**. Pilih kamera yang ingin dipakai untuk pemantauan:")
    labels = [camera_label(c) for c in cameras]
    default_idx = 0
    saved_name = st.session_state.get("saved_camera_name")
    for i, c in enumerate(cameras):
        if st.session_state.camera_index is not None and c["index"] == st.session_state.camera_index:
            default_idx = i
            break
        if saved_name and c["name"] == saved_name:
            default_idx = i
    picked = st.radio("Kamera:", labels, index=default_idx, label_visibility="collapsed")
    d_col1, d_col2 = st.columns(2)
    with d_col1:
        if st.button("▶️ Gunakan Kamera Ini", type="primary", width="stretch"):
            _start_camera_stream(cameras[labels.index(picked)])
            st.rerun()
    with d_col2:
        if st.button("Batal", type="secondary", width="stretch"):
            st.rerun()

# ==============================================================================
# 2. MODERN SAAS STUDIO DESIGN SYSTEM & REFINED LAYOUT CSS
# ==============================================================================
st.markdown("""
<style>
    /* Google Fonts: Plus Jakarta Sans & JetBrains Mono */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* Global Canvas Reset */
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', system-ui, -apple-system, sans-serif !important;
        background-color: #F8FAFC !important;
        color: #0F172A !important;
        letter-spacing: -0.01em;
    }
    
    /* Clean up default Streamlit chrome: Hilangkan Deploy, Running Status/Stop, & Menu Titik Tiga.
       CATATAN: stToolbar TIDAK disembunyikan, karena di Streamlit versi baru tombol
       untuk membuka kembali sidebar (stExpandSidebarButton) berada di dalam toolbar. */
    #MainMenu,
    [data-testid="stMainMenu"],
    .stDeployButton,
    [data-testid="stDeployButton"],
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    [data-testid="stToolbarActionElement"],
    [data-testid="stStatusWidget"],
    .stStatusWidget,
    footer,
    [data-testid="stDecoration"] {
        display: none !important;
        visibility: hidden !important;
        width: 0 !important;
        height: 0 !important;
        opacity: 0 !important;
        pointer-events: none !important;
    }
    
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.0rem !important;
        z-index: 99 !important;
    }
    
    /* Tombol Collapse / Expand Sidebar */
    [data-testid="stSidebarCollapseButton"] {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05) !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stSidebarCollapseButton"]:hover {
        background: #F1F5F9 !important;
        border-color: #CBD5E1 !important;
    }

    /* Tombol untuk membuka kembali sidebar setelah disembunyikan (berbagai versi Streamlit) */
    [data-testid="stToolbar"] {
        background: transparent !important;
    }
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: flex !important;
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
        z-index: 1000 !important;
    }
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapsedControl"] button,
    [data-testid="collapsedControl"] button {
        background: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
    }
    [data-testid="stExpandSidebarButton"]:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover,
    [data-testid="collapsedControl"] button:hover {
        background: #F1F5F9 !important;
        border-color: #CBD5E1 !important;
    }
    
    .block-container {
        padding: 0.8rem 2.2rem 2.5rem 2.2rem !important;
        max-width: 1540px !important;
    }
    
    /* Typography & Text Rules */
    p, span, div, label, h1, h2, h3, h4, h5, h6 {
        color: #0F172A;
    }
    
    button, button p, button span, button div, [role="button"] p, [role="button"] span {
        color: inherit !important;
        -webkit-text-fill-color: inherit !important;
    }
    
    /* Label Widget */
    [data-testid="stWidgetLabel"] label, [data-testid="stWidgetLabel"] p {
        color: #0F172A !important;
        font-weight: 700 !important;
        font-size: 0.84rem !important;
        margin-bottom: 6px !important;
    }
    
    /* Input Fields */
    input, textarea, [data-baseweb="input"] input {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        background-color: #FFFFFF !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
    }
    input::placeholder, textarea::placeholder {
        color: #94A3B8 !important;
        -webkit-text-fill-color: #94A3B8 !important;
        font-weight: 400 !important;
    }
    div[data-baseweb="input"] {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
        transition: all 0.2s ease !important;
    }
    div[data-baseweb="input"]:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
    }
    
    /* Selectbox & Dropdown */
    div[data-baseweb="select"] {
        background-color: #FFFFFF !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
    }
    div[data-baseweb="select"] * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        font-weight: 600 !important;
    }
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.08), 0 8px 10px -6px rgba(0, 0, 0, 0.04) !important;
    }
    li[role="option"], div[role="option"] {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        background-color: #FFFFFF !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        padding: 9px 14px !important;
    }
    li[role="option"]:hover, div[role="option"]:hover, li[aria-selected="true"] {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    
    /* File Uploader */
    div[data-testid="stFileUploader"] {
        margin-bottom: 12px !important;
    }
    div[data-testid="stFileUploader"] section {
        background-color: #F8FAFC !important;
        border: 1.5px dashed #CBD5E1 !important;
        border-radius: 14px !important;
        padding: 22px 16px !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stFileUploader"] section:hover {
        border-color: #2563EB !important;
        background-color: #EFF6FF !important;
    }
    div[data-testid="stFileUploader"] * {
        color: #0F172A !important;
    }
    div[data-testid="stFileUploader"] small {
        color: #64748B !important;
    }
    div[data-testid="stFileUploader"] button {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        font-weight: 600 !important;
        padding: 6px 14px !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    }
    
    /* Expanders */
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02) !important;
        overflow: hidden !important;
    }
    [data-testid="stExpander"] summary {
        color: #0F172A !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
    }
    
    /* Dataframe Table */
    div[data-testid="stDataFrame"] {
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        overflow: hidden !important;
        background: #FFFFFF !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02) !important;
    }
    div[data-testid="stDataFrame"] * {
        color: #0F172A !important;
        font-size: 0.85rem !important;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
        padding-top: 12px !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #F1F5F9 !important;
        margin: 14px 0 !important;
    }
    
    .brand-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 8px 18px 8px;
    }
    .brand-logo-squircle {
        width: 42px;
        height: 42px;
        background: linear-gradient(135deg, #2563EB 0%, #1E40AF 100%);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 1.30rem;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }
    .brand-text {
        font-weight: 800;
        font-size: 1.15rem;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    .brand-subtitle {
        font-size: 0.72rem;
        color: #64748B;
        font-weight: 500;
    }
    
    .nav-category {
        font-size: 0.70rem;
        font-weight: 800;
        color: #94A3B8;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 10px 8px 6px 8px;
    }
    
    /* Sidebar Radio Nav Items (mendukung DOM Streamlit lama & baru) */
    [data-testid="stSidebar"] [data-testid="stRadio"] > label[data-testid="stWidgetLabel"] {
        display: none !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 4px !important;
        width: 100% !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"],
    [data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
    [data-testid="stSidebar"] [role="radiogroup"] > div {
        width: 100% !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        padding: 10px 14px !important;
        border-radius: 10px !important;
        cursor: pointer !important;
        transition: all 0.15s ease !important;
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        margin: 0 !important;
    }
    /* Sembunyikan lingkaran radio */
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
    [data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
        display: none !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label p,
    [data-testid="stSidebar"] [role="radiogroup"] label span {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.89rem !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover p {
        color: #0F172A !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"],
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, #EFF6FF 0%, #F5F9FF 100%) !important;
        border: 1px solid #BFDBFE !important;
        box-shadow: inset 3px 0 0 #2563EB !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] p,
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
        color: #1D4ED8 !important;
        font-weight: 800 !important;
    }
    
    /* ---------- Page Hero Header ---------- */
    .page-hero {
        position: relative;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        background: linear-gradient(120deg, #FFFFFF 0%, #FFFFFF 55%, #EEF4FF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 20px 26px;
        margin: 4px 0 18px 0;
        box-shadow: 0 4px 18px -6px rgba(15, 23, 42, 0.06);
        overflow: hidden;
    }
    .page-hero::before {
        content: "";
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 4px;
        background: linear-gradient(180deg, #2563EB 0%, #7C3AED 100%);
    }
    .page-hero-left { display: flex; align-items: center; gap: 16px; min-width: 0; }
    .page-hero-icon {
        width: 50px; height: 50px; flex-shrink: 0;
        border-radius: 14px;
        background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%);
        display: flex; align-items: center; justify-content: center;
        font-size: 1.45rem;
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.28);
    }
    .page-hero-title {
        font-size: 1.45rem; font-weight: 800; color: #0F172A;
        letter-spacing: -0.025em; margin: 0; line-height: 1.2;
    }
    .page-hero-sub { font-size: 0.86rem; color: #64748B; margin-top: 3px; }
    .page-hero-right { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
    
    .pill {
        display: inline-flex; align-items: center; gap: 6px;
        border-radius: 9999px; padding: 5px 12px;
        font-size: 0.76rem; font-weight: 700; white-space: nowrap;
        border: 1px solid #E2E8F0; background: #FFFFFF; color: #334155;
    }
    .pill-green { background: #F0FDF4; border-color: #BBF7D0; color: #15803D; }
    .pill-blue { background: #EFF6FF; border-color: #BFDBFE; color: #1D4ED8; }
    .pill-amber { background: #FFFBEB; border-color: #FDE68A; color: #B45309; }
    .pill-red { background: #FEF2F2; border-color: #FECACA; color: #B91C1C; }
    .pill-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; }
    .pill-dot.live { animation: pulse-dot 1.6s ease-in-out infinite; }
    @keyframes pulse-dot { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
    
    /* ---------- Section Title ---------- */
    .section-title {
        display: flex; align-items: center; gap: 10px;
        margin: 2px 0 10px 0;
    }
    .section-num {
        width: 24px; height: 24px; border-radius: 8px;
        background: #0F172A; color: #FFFFFF !important;
        font-size: 0.74rem; font-weight: 800;
        display: inline-flex; align-items: center; justify-content: center;
    }
    .section-title-text { font-size: 0.95rem; font-weight: 800; color: #0F172A; }
    .section-title-sub { font-size: 0.78rem; color: #64748B; font-weight: 500; }
    
    /* ---------- Bordered containers (st.container(border=True)) ---------- */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) {
        border-radius: 16px !important;
    }
    
    /* ---------- Shot Cards (Registrasi) ---------- */
    .shot-meta { font-size: 0.74rem; color: #475569; line-height: 1.35; margin-top: 2px; }
    .shot-meta b { color: #0F172A; }
    .pose-guide {
        display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 4px 0 12px 0;
    }
    .pose-step {
        border: 1px solid #E2E8F0; border-radius: 12px; padding: 9px 10px;
        background: #F8FAFC; font-size: 0.76rem; color: #475569; line-height: 1.3;
    }
    .pose-step b { display: block; color: #0F172A; font-size: 0.80rem; margin-bottom: 2px; }
    .pose-step.done { background: #F0FDF4; border-color: #BBF7D0; }
    .pose-step.done b { color: #15803D; }
    .pose-step.active { background: #EFF6FF; border-color: #93C5FD; box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.10); }
    .pose-step.active b { color: #1D4ED8; }
    
    .cam-placeholder {
        border: 2px dashed #CBD5E1; border-radius: 16px; background: #F8FAFC;
        min-height: 300px; display: flex; flex-direction: column;
        align-items: center; justify-content: center; text-align: center;
        padding: 24px; color: #64748B; font-size: 0.85rem;
    }
    
    /* ---------- Member Directory Card ---------- */
    .member-card { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .member-avatar {
        width: 48px; height: 48px; border-radius: 12px; object-fit: cover; flex-shrink: 0;
        border: 1px solid #E2E8F0; background: #F1F5F9;
        display: flex; align-items: center; justify-content: center; font-size: 1.2rem;
    }
    .member-name {
        font-weight: 800; font-size: 0.90rem; color: #0F172A;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    }
    .member-meta { font-size: 0.74rem; color: #64748B; margin: 1px 0 4px 0; }
    .member-meta code {
        color: #0F172A !important; background: #F1F5F9 !important;
        padding: 1px 6px; border-radius: 5px; font-size: 0.72rem;
    }
    .mini-badge {
        display: inline-block; font-size: 0.66rem; font-weight: 700;
        padding: 2px 8px; border-radius: 9999px;
    }
    .mini-green { background: #DCFCE7; color: #166534; }
    .mini-amber { background: #FEF3C7; color: #92400E; }
    .mini-slate { background: #F1F5F9; color: #475569; }
    .feed-thumb { width: 30px; height: 30px; border-radius: 8px; object-fit: cover; border: 1px solid #E2E8F0; }
    
    /* Segmented control sedikit lebih tegas */
    [data-testid="stButtonGroup"] button { font-weight: 700 !important; }
    
    /* Hardware Card Pill */
    .hw-badge-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 12px;
        font-size: 0.78rem;
        color: #475569;
        margin-top: 6px;
    }
    
    /* Main Workspace Surfaces */
    .main-workspace {
        background: #FFFFFF;
        border-radius: 20px;
        box-shadow: 0 4px 20px -2px rgba(15, 23, 42, 0.04), 0 2px 6px -1px rgba(15, 23, 42, 0.02);
        border: 1px solid #E2E8F0;
        padding: 28px 32px 32px 32px;
        margin-top: 2px;
    }
    
    .workspace-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 22px;
        padding-bottom: 16px;
        border-bottom: 1px solid #F1F5F9;
    }
    .ws-title {
        font-size: 1.50rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin: 0;
    }
    .ws-sub {
        font-size: 0.86rem;
        color: #64748B;
        margin-top: 4px;
        font-weight: 400;
    }
    
    .status-badge {
        background: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 9999px;
        padding: 5px 14px;
        font-size: 0.78rem;
        font-weight: 700;
        color: #15803D;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    
    /* Dashed Viewport Container */
    .studio-viewport {
        border: 2px dashed #CBD5E1;
        border-radius: 18px;
        background: #F8FAFC;
        min-height: 440px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
        padding: 36px 24px;
        transition: border-color 0.2s ease;
    }
    .studio-viewport:hover {
        border-color: #94A3B8;
    }
    .studio-squircle {
        width: 60px;
        height: 60px;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.75rem;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
    }
    
    /* Action Toolbar Container */
    .action-toolbar-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 10px 14px;
        margin-bottom: 16px;
    }
    
    /* Side Analytics & Metric Cards */
    .side-panel-header {
        font-size: 0.70rem;
        font-weight: 800;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 10px;
    }
    .stat-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 14px 16px;
        transition: all 0.2s ease;
    }
    .stat-card:hover {
        border-color: #CBD5E1;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
    }
    .stat-card-accent-emerald {
        background: #F0FDF4;
        border: 1px solid #DCFCE7;
    }
    .stat-card-accent-red {
        background: #FEF2F2;
        border: 1px solid #FEE2E2;
    }
    .stat-val {
        font-size: 1.80rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
        letter-spacing: -0.02em;
    }
    
    /* Activity Feed Item */
    .feed-card-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
        transition: all 0.15s ease;
    }
    .feed-card-item:hover {
        border-color: #CBD5E1;
        transform: translateX(2px);
    }
    
    /* Button Design System */
    .stButton, div[data-testid="stFormSubmitButton"] {
        display: flex !important;
        align-items: center !important;
    }
    
    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        border-radius: 10px !important;
        height: 42px !important;
        min-height: 42px !important;
        max-height: 42px !important;
        padding: 0 18px !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        transition: all 0.15s ease !important;
        box-sizing: border-box !important;
        letter-spacing: -0.01em !important;
    }
    
    .stButton > button *,
    div[data-testid="stFormSubmitButton"] > button * {
        border: none !important;
        background: transparent !important;
        background-color: transparent !important;
        box-shadow: none !important;
        outline: none !important;
        padding: 0 !important;
        margin: 0 !important;
        line-height: normal !important;
    }
    
    /* Primary Button: Sleek Dark Obsidian with Crisp White Text */
    button[kind="primary"],
    button[data-testid="baseButton-primary"],
    div[data-testid="stFormSubmitButton"] > button,
    .stButton > button[kind="primary"] {
        background-color: #0F172A !important;
        border: 1px solid #0F172A !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        box-shadow: 0 2px 4px rgba(15, 23, 42, 0.12) !important;
    }
    button[kind="primary"] *,
    button[data-testid="baseButton-primary"] *,
    div[data-testid="stFormSubmitButton"] > button *,
    .stButton > button[kind="primary"] * {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    button[kind="primary"]:hover,
    button[data-testid="baseButton-primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    .stButton > button[kind="primary"]:hover {
        background-color: #1E293B !important;
        border-color: #1E293B !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.18) !important;
    }
    
    /* Secondary Button: Clean White with Crisp Slate Border */
    button[kind="secondary"],
    button[data-testid="baseButton-secondary"],
    .stButton > button[kind="secondary"],
    .stButton > button:not([kind="primary"]) {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
    }
    button[kind="secondary"] *,
    button[data-testid="baseButton-secondary"] *,
    .stButton > button[kind="secondary"] *,
    .stButton > button:not([kind="primary"]) * {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
    }
    button[kind="secondary"]:hover,
    button[data-testid="baseButton-secondary"]:hover,
    .stButton > button[kind="secondary"]:hover,
    .stButton > button:not([kind="primary"]):hover {
        background-color: #F8FAFC !important;
        border-color: #94A3B8 !important;
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05) !important;
    }

    /* Tombol nonaktif harus terlihat nonaktif */
    .stButton > button:disabled,
    .stButton > button[disabled],
    div[data-testid="stFormSubmitButton"] > button:disabled {
        opacity: 0.42 !important;
        cursor: not-allowed !important;
        transform: none !important;
        box-shadow: none !important;
    }

    /* Delete Button (Trash Icon) */
    button[help*="Hapus"],
    button[aria-label*="Hapus"],
    button[aria-label*="del_"] {
        background-color: #FEF2F2 !important;
        border: 1px solid #FECACA !important;
        color: #DC2626 !important;
        -webkit-text-fill-color: #DC2626 !important;
        width: 38px !important;
        height: 38px !important;
        min-height: 38px !important;
        padding: 0 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }
    button[help*="Hapus"]:hover,
    button[aria-label*="Hapus"]:hover,
    button[aria-label*="del_"]:hover {
        background-color: #FEE2E2 !important;
        border-color: #F87171 !important;
        color: #B91C1C !important;
        -webkit-text-fill-color: #B91C1C !important;
        transform: translateY(-1px) !important;
    }

    /* =====================================================================
       DESIGN SYSTEM v2 — lapisan penyempurnaan tampilan (override)
       ===================================================================== */
    :root {
        --sa-bg: #F4F6FB;
        --sa-card: #FFFFFF;
        --sa-border: #E6EAF2;
        --sa-border-strong: #D5DCE8;
        --sa-text: #0F172A;
        --sa-muted: #64748B;
        --sa-primary: #2563EB;
        --sa-primary-2: #4F46E5;
        --sa-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 6px 20px -8px rgba(16, 24, 40, 0.10);
        --sa-shadow-lg: 0 2px 4px rgba(16, 24, 40, 0.04), 0 16px 40px -12px rgba(16, 24, 40, 0.18);
    }
    .stApp {
        background:
            radial-gradient(1200px 500px at 85% -120px, rgba(79, 70, 229, 0.07), transparent 60%),
            radial-gradient(900px 400px at 10% -150px, rgba(37, 99, 235, 0.06), transparent 60%),
            var(--sa-bg) !important;
    }
    html, body, .stApp { background-color: var(--sa-bg) !important; }
    .block-container { padding-top: 1.2rem !important; }

    /* ---------- Kartu (st.container dengan key "card_...") ---------- */
    [class*="st-key-card_"] {
        background: var(--sa-card) !important;
        border: 1px solid var(--sa-border) !important;
        border-radius: 18px !important;
        box-shadow: var(--sa-shadow) !important;
        padding: 18px 20px !important;
    }
    [class*="st-key-card_member_"] {
        padding: 12px 14px !important;
        border-radius: 14px !important;
        transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
    }
    [class*="st-key-card_member_"] [data-testid="stMarkdownContainer"],
    [class*="st-key-card_member_"] [data-testid="stMarkdown"] { margin-bottom: 0 !important; overflow: visible !important; }
    [class*="st-key-card_member_"] .member-card { padding: 2px 0 4px 0; }
    [class*="st-key-card_member_"]:hover {
        border-color: #BFD0F5 !important;
        box-shadow: var(--sa-shadow-lg) !important;
        transform: translateY(-1px);
    }
    .page-hero { box-shadow: var(--sa-shadow) !important; border-color: var(--sa-border) !important; }
    .stat-card {
        background: var(--sa-card) !important;
        border: 1px solid var(--sa-border) !important;
        border-radius: 16px !important;
        box-shadow: var(--sa-shadow) !important;
    }

    /* ---------- Tombol ---------- */
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"],
    div[data-testid="stFormSubmitButton"] > button,
    .stButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background: linear-gradient(135deg, var(--sa-primary) 0%, var(--sa-primary-2) 100%) !important;
        border: 1px solid transparent !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        box-shadow: 0 6px 16px -6px rgba(37, 99, 235, 0.55) !important;
    }
    button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #4338CA 100%) !important;
        border-color: transparent !important;
        box-shadow: 0 10px 22px -8px rgba(37, 99, 235, 0.65) !important;
    }
    .stDownloadButton > button * { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important; }
    .stDownloadButton > button {
        border-radius: 10px !important; height: 42px !important; font-weight: 700 !important; padding: 0 18px !important;
    }
    .stButton > button:not([kind="primary"]) { border-color: var(--sa-border-strong) !important; }
    .stButton > button:not([kind="primary"]):hover { border-color: #93B4F5 !important; background: #F5F8FF !important; }
    [data-testid="stPopoverButton"] {
        border-radius: 10px !important; border: 1px solid var(--sa-border-strong) !important; background: #FFFFFF !important;
        height: 40px !important;
    }
    [data-testid="stPopoverButton"]:hover { border-color: #FCA5A5 !important; background: #FEF2F2 !important; }

    /* ---------- Segmented control ---------- */
    [data-testid="stButtonGroup"] button {
        border-radius: 10px !important;
        min-height: 38px !important;
        padding: 0 16px !important;
    }
    [data-testid="stButtonGroup"] button[kind*="Active"],
    [data-testid="stButtonGroup"] button[aria-checked="true"] {
        background: #EEF4FF !important;
        border-color: #93B4F5 !important;
        color: #1D4ED8 !important;
    }
    [data-testid="stButtonGroup"] button[kind*="Active"] *,
    [data-testid="stButtonGroup"] button[aria-checked="true"] * { color: #1D4ED8 !important; font-weight: 800 !important; }

    /* ---------- Input ---------- */
    div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
        border-color: var(--sa-border-strong) !important;
        border-radius: 11px !important;
        min-height: 42px !important;
    }
    div[data-baseweb="select"] > div:focus-within { border-color: var(--sa-primary) !important; box-shadow: 0 0 0 3px rgba(37,99,235,.12) !important; }

    /* ---------- Alert / notifikasi ---------- */
    div[data-testid="stAlert"] > div, div[data-testid="stAlertContainer"] {
        border-radius: 14px !important;
        border: 1px solid rgba(15, 23, 42, 0.06) !important;
    }
    div[data-testid="stAlert"] p { font-size: 0.88rem !important; }
    div[data-testid="stToast"] {
        border-radius: 14px !important; box-shadow: var(--sa-shadow-lg) !important; border: 1px solid var(--sa-border) !important;
    }

    /* ---------- Dialog ---------- */
    div[role="dialog"] {
        border-radius: 20px !important;
        box-shadow: 0 30px 80px -20px rgba(15, 23, 42, 0.35) !important;
        border: 1px solid var(--sa-border) !important;
    }
    div[role="dialog"] [role="radiogroup"] label {
        border: 1px solid var(--sa-border) !important; border-radius: 12px !important;
        padding: 10px 14px !important; margin-bottom: 6px !important; width: 100% !important;
        transition: all .15s ease;
    }
    div[role="dialog"] [role="radiogroup"] label:hover { background: #F5F8FF !important; border-color: #BFD0F5 !important; }
    div[role="dialog"] [role="radiogroup"] label[data-selected="true"],
    div[role="dialog"] [role="radiogroup"] label:has(input:checked) { background: #EEF4FF !important; border-color: #93B4F5 !important; }

    /* ---------- Gambar ---------- */
    [data-testid="stImage"] img { border-radius: 12px; }
    .st-key-live_viewport [data-testid="stImage"] img,
    .st-key-reg_viewport [data-testid="stImage"] img {
        border-radius: 16px; box-shadow: 0 18px 40px -18px rgba(15, 23, 42, 0.45);
    }

    /* ---------- Sidebar v2 ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #FBFCFF 100%) !important;
        border-right: 1px solid var(--sa-border) !important;
    }
    .brand-logo-squircle { background: linear-gradient(135deg, #2563EB 0%, #7C3AED 100%) !important; }
    .brand-version {
        display: inline-block; margin-left: 6px; padding: 1px 7px; border-radius: 999px;
        font-size: 0.62rem; font-weight: 800; color: #4F46E5; background: #EEF2FF; vertical-align: middle;
    }
    .sys-card {
        background: #FFFFFF; border: 1px solid var(--sa-border); border-radius: 14px;
        padding: 12px 14px; box-shadow: var(--sa-shadow); font-size: 0.78rem; color: #475569;
    }
    .sys-row { display: flex; justify-content: space-between; align-items: center; padding: 5px 0; gap: 8px; }
    .sys-row + .sys-row { border-top: 1px dashed #EEF1F6; }
    .sys-row span:first-child { color: #64748B; }
    .sys-row b { color: #0F172A; font-weight: 700; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 150px; }
    .sidebar-footer { font-size: 0.70rem; color: #94A3B8; text-align: center; padding: 18px 6px 4px 6px; line-height: 1.5; }

    /* ---------- Live viewport ---------- */
    .monitor-screen {
        position: relative; border-radius: 18px; min-height: 430px; overflow: hidden;
        background:
            linear-gradient(rgba(255,255,255,0.035) 1px, transparent 1px) 0 0 / 28px 28px,
            linear-gradient(90deg, rgba(255,255,255,0.035) 1px, transparent 1px) 0 0 / 28px 28px,
            radial-gradient(800px 380px at 50% 40%, #16213A 0%, #0B1220 70%);
        display: flex; flex-direction: column; align-items: center; justify-content: center;
        text-align: center; padding: 32px 24px; color: #CBD5E1;
        box-shadow: 0 18px 40px -18px rgba(15, 23, 42, 0.55);
    }
    .monitor-screen .corner { position: absolute; width: 26px; height: 26px; border-color: rgba(147, 180, 245, 0.55); border-style: solid; }
    .monitor-screen .tl { top: 16px; left: 16px; border-width: 2px 0 0 2px; border-top-left-radius: 8px; }
    .monitor-screen .tr { top: 16px; right: 16px; border-width: 2px 2px 0 0; border-top-right-radius: 8px; }
    .monitor-screen .bl { bottom: 16px; left: 16px; border-width: 0 0 2px 2px; border-bottom-left-radius: 8px; }
    .monitor-screen .br { bottom: 16px; right: 16px; border-width: 0 2px 2px 0; border-bottom-right-radius: 8px; }
    .monitor-icon {
        width: 66px; height: 66px; border-radius: 20px; display: flex; align-items: center; justify-content: center;
        font-size: 1.8rem; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); margin-bottom: 14px;
    }
    .monitor-title { color: #F1F5F9 !important; font-weight: 800; font-size: 1.12rem; margin-bottom: 6px; }
    .monitor-sub { color: #94A3B8 !important; font-size: 0.85rem; max-width: 440px; line-height: 1.5; margin-bottom: 16px; }
    .monitor-chip {
        display: inline-flex; gap: 8px; align-items: center; padding: 6px 14px; border-radius: 999px;
        background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12); color: #CBD5E1 !important;
        font-size: 0.76rem; font-weight: 600;
    }
    .live-statusbar {
        display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
        background: #FFFFFF; border: 1px solid var(--sa-border); border-radius: 14px;
        padding: 10px 14px; box-shadow: var(--sa-shadow); margin-top: 10px; font-size: 0.8rem; color: #334155;
    }
    .live-statusbar .stat { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; background: #F1F5F9; font-weight: 700; }
    .live-statusbar .stat.live { background: #FEF2F2; color: #B91C1C; }
    .live-statusbar .stat.ok { background: #F0FDF4; color: #15803D; }

    /* ---------- KPI cards ---------- */
    .kpi-grid { display: grid; gap: 12px; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid var(--sa-border); border-radius: 16px; padding: 14px 16px;
        box-shadow: var(--sa-shadow); display: flex; align-items: center; gap: 12px; min-width: 0;
    }
    .kpi-icon {
        width: 42px; height: 42px; border-radius: 12px; flex-shrink: 0;
        display: flex; align-items: center; justify-content: center; font-size: 1.15rem;
    }
    .kpi-label { font-size: 0.68rem; font-weight: 800; color: #64748B; text-transform: uppercase; letter-spacing: 0.06em; }
    .kpi-value { font-size: 1.55rem; font-weight: 800; color: #0F172A; line-height: 1.15; letter-spacing: -0.02em; }
    .kpi-sub { font-size: 0.72rem; color: #94A3B8; font-weight: 500; }
    .ic-blue { background: #EEF4FF; } .ic-green { background: #ECFDF5; } .ic-red { background: #FEF2F2; } .ic-violet { background: #F3F0FF; } .ic-amber { background: #FFFBEB; }
    .ring-card {
        background: #FFFFFF; border: 1px solid var(--sa-border); border-radius: 16px; padding: 14px 16px;
        box-shadow: var(--sa-shadow); display: flex; align-items: center; gap: 16px;
    }
    .ring {
        --p: 0; --c: #10B981;
        width: 78px; height: 78px; border-radius: 50%; flex-shrink: 0;
        background: conic-gradient(var(--c) calc(var(--p) * 1%), #E9EDF4 0);
        display: flex; align-items: center; justify-content: center;
    }
    .ring::before { content: ""; position: absolute; }
    .ring-inner {
        width: 60px; height: 60px; border-radius: 50%; background: #FFFFFF;
        display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 0.95rem; color: #0F172A;
    }
    .legend-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }

    /* ---------- Feed v2 ---------- */
    .feed-card-item { border-radius: 12px !important; border-color: var(--sa-border) !important; padding: 9px 12px !important; }
    .feed-card-item:hover { border-color: #BFD0F5 !important; box-shadow: var(--sa-shadow); }
    .feed-thumb { width: 36px !important; height: 36px !important; border-radius: 10px !important; }
    .chip-ok { background: #DCFCE7; color: #166534; }
    .chip-bad { background: #FEE2E2; color: #991B1B; }
    .chip { font-weight: 800; font-size: 0.64rem; padding: 3px 8px; border-radius: 999px; letter-spacing: 0.02em; white-space: nowrap; }

    /* ---------- Dataframe & chart ---------- */
    div[data-testid="stDataFrame"] { border-radius: 14px !important; border-color: var(--sa-border) !important; box-shadow: var(--sa-shadow) !important; }
    [data-testid="stVegaLiteChart"] { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. SIDEBAR NAVIGATION & KONTROL
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div class="brand-header">
        <div class="brand-logo-squircle">🛡️</div>
        <div>
            <div class="brand-text">SentinelAI<span class="brand-version">v2</span></div>
            <div class="brand-subtitle">Smart Attendance System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="nav-category">MENU UTAMA</div>', unsafe_allow_html=True)
    
    nav_selection = st.radio(
        "Pilih Menu:",
        [
            "📸  Live Monitoring",
            "👤  Registrasi Anggota",
            "📊  Riwayat Presensi"
        ],
        label_visibility="collapsed"
    )

    # Saat pindah halaman: matikan semua kamera agar tidak saling berebut perangkat
    if st.session_state.get("_prev_nav") != nav_selection:
        st.session_state.streaming = False
        st.session_state.reg_cam_on = False
        st.session_state._prev_nav = nav_selection

    st.markdown("---")
    
    st.markdown('<div class="nav-category">KONFIGURASI AI</div>', unsafe_allow_html=True)
    with st.expander("⚙️ Kalibrasi Sensitivitas", expanded=False):
        conf_slider = st.slider("Confidence Deteksi Masker", 0.10, 0.90, step=0.05, key="set_conf",
                                on_change=_persist_ai_settings,
                                help="Ambang batas deteksi YOLOv8 (default 0.25)")
        dist_slider = st.slider("Toleransi Jarak Biometrik", 0.40, 1.00, step=0.01, key="set_dist",
                                on_change=_persist_ai_settings,
                                help=(f"Batas jarak FaceNet untuk wajah tanpa masker (default {DEFAULT_DISTANCE_THRESHOLD}). "
                                      f"Wajah bermasker otomatis +{MASKED_EXTRA_TOLERANCE} (maks {MASKED_MAX_THRESHOLD}). "
                                      "Lebih kecil = lebih ketat (lebih sedikit salah nama, tapi lebih sering 'Memverifikasi').")
                                )
        cooldown_mins = st.number_input("Cooldown Presensi (Menit)", min_value=1, max_value=60, step=1,
                                        key="set_cooldown", on_change=_persist_ai_settings)
        is_default = (
            abs(float(conf_slider) - DEFAULT_SETTINGS["conf_threshold"]) < 1e-6
            and abs(float(dist_slider) - DEFAULT_SETTINGS["distance_threshold"]) < 1e-6
            and int(cooldown_mins) == DEFAULT_SETTINGS["cooldown_minutes"]
        )
        st.button("↺ Kembalikan ke Default", key="reset_ai_settings", on_click=_reset_ai_settings,
                  disabled=is_default, width="stretch")
        if st.session_state.get("settings_save_error"):
            st.error(f"Gagal menyimpan pengaturan: {st.session_state.settings_save_error}")
        elif st.session_state.get("settings_saved_at"):
            st.caption(f"💾 Tersimpan otomatis • {st.session_state.settings_saved_at}")
        else:
            st.caption("💾 Perubahan tersimpan otomatis")
        
    st.markdown('<div class="nav-category">STATUS SISTEM</div>', unsafe_allow_html=True)
    n_members = len(db_manager.get_all_users())
    try:
        today_sum = db_manager.get_today_summary()
        today_logs = today_sum.get("total_logs", 0)
    except Exception:
        today_logs = 0
    engine_row = (
        '<span style="color:#15803D; font-weight:800;">● CUDA aktif</span>' if HAS_CUDA
        else '<span style="color:#D97706; font-weight:800;">● Mode CPU</span>'
    )
    st.markdown(f"""
    <div class="sys-card">
        <div class="sys-row"><span>Engine</span>{engine_row}</div>
        <div class="sys-row"><span>Perangkat</span><b title="{esc(GPU_NAME)}">{esc(GPU_NAME)}</b></div>
        <div class="sys-row"><span>Model</span><b title="{esc(Path(face_engine.yolo_path).name)}">{esc(Path(face_engine.yolo_path).name)}</b></div>
        <div class="sys-row"><span>Anggota</span><b>{n_members} orang</b></div>
        <div class="sys-row"><span>Log hari ini</span><b>{today_logs}</b></div>
    </div>
    <div class="sidebar-footer">SentinelAI · YOLOv8 + FaceNet<br>Tugas Besar Deep Learning · UMB</div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 4. MAIN WORKSPACE CONTAINER
# ==============================================================================

# ------------------------------------------------------------------------------
# VIEW 1: LIVE MONITORING
# ------------------------------------------------------------------------------
if "Live Monitoring" in nav_selection:
    live_pill = (
        '<span class="pill pill-red"><span class="pill-dot live"></span>LIVE</span>'
        if st.session_state.streaming else
        '<span class="pill"><span class="pill-dot" style="color:#94A3B8;"></span>Standby</span>'
    )
    page_header(
        "📸", "Live Monitoring & Mask Protocol",
        "Pengawasan kepatuhan masker dan pencocokan biometrik presensi secara real-time.",
        live_pill + hw_pill(),
    )
    
    col_viewport, col_side_analytics = st.columns([68, 32], gap="large")
    
    with col_viewport:
        demo_video_path = ROOT_DIR / "runs" / "detect" / "demo_webcam" / "0.avi"
        has_demo = demo_video_path.exists()
        
        src_list = [SRC_DEMO, SRC_UPLOAD, SRC_CAMERA]
        if not has_demo:
            src_list.remove(SRC_DEMO)
            
        # Toolbar dalam kartu
        with st.container(border=True, key="card_live_toolbar"):
            t_col1, t_col2, t_col3 = st.columns([5, 3, 2], vertical_alignment="center")
            with t_col1:
                if st.session_state.get("live_source") not in src_list:
                    saved_src = st.session_state.get("saved_stream_source")
                    st.session_state.live_source = saved_src if saved_src in src_list else src_list[0]
                chosen_source = st.selectbox("Sumber Masukan Stream:", src_list, key="live_source",
                                             on_change=_persist_stream_source, label_visibility="collapsed")
            with t_col2:
                start_btn = st.button("▶️ Mulai Pemantauan", type="primary", width="stretch")
            with t_col3:
                stop_btn = st.button("⏹️ Hentikan", type="secondary", width="stretch")
                
            uploaded_video = None
            if chosen_source == SRC_UPLOAD:
                uploaded_video = st.file_uploader("Pilih Berkas Video Uji:", type=["mp4", "avi", "mov", "mkv"])
            
        live_viewport = st.container(key="live_viewport")
        with live_viewport:
            video_screen = st.empty()
            status_banner = st.empty()
        
        if not st.session_state.streaming:
            src_hint = {
                SRC_CAMERA: "Kamera akan dipilih setelah menekan <b>Mulai Pemantauan</b>.",
                SRC_UPLOAD: "Unggah video uji lalu tekan <b>Mulai Pemantauan</b>.",
                SRC_DEMO: "Tekan <b>Mulai Pemantauan</b> untuk memutar video demo.",
            }.get(chosen_source, "")
            video_screen.markdown(f"""
            <div class="monitor-screen">
                <span class="corner tl"></span><span class="corner tr"></span>
                <span class="corner bl"></span><span class="corner br"></span>
                <div class="monitor-icon">📹</div>
                <div class="monitor-title">Viewport Pemantauan Siap</div>
                <div class="monitor-sub">Sumber: <b style="color:#E2E8F0;">{esc(chosen_source)}</b><br>{src_hint}</div>
                <div class="monitor-chip">⚡ {esc(GPU_NAME)}</div>
            </div>
            """, unsafe_allow_html=True)

    with col_side_analytics:
        st.markdown('<div class="side-panel-header">RINGKASAN PRESENSI HARI INI</div>', unsafe_allow_html=True)
        summary = db_manager.get_today_summary()
        pct = summary['patuh_pct']
        has_logs = summary['total_logs'] > 0
        ring_color = "#10B981" if pct >= 75 else ("#F59E0B" if pct >= 50 else "#EF4444")
        if not has_logs:
            ring_color = "#CBD5E1"
        st.markdown(f"""
        <div class="kpi-grid" style="grid-template-columns: 1fr 1fr; margin-bottom: 12px;">
            <div class="kpi-card">
                <div class="kpi-icon ic-blue">👥</div>
                <div><div class="kpi-label">Hadir Unik</div><div class="kpi-value">{summary['total_present']}</div><div class="kpi-sub">personil</div></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-icon ic-violet">🧾</div>
                <div><div class="kpi-label">Total Log</div><div class="kpi-value">{summary['total_logs']}</div><div class="kpi-sub">verifikasi AI</div></div>
            </div>
        </div>
        <div class="ring-card" style="margin-bottom: 18px;">
            <div class="ring" style="--p: {pct if has_logs else 0}; --c: {ring_color};"><div class="ring-inner">{f"{pct:.0f}%" if has_logs else "–"}</div></div>
            <div style="min-width:0;">
                <div class="kpi-label">Kepatuhan Masker</div>
                <div style="font-size:0.8rem; color:#475569; margin-top:6px; line-height:1.7;">
                    <div><span class="legend-dot" style="background:#10B981;"></span>Patuh <b>{summary['total_patuh']}</b></div>
                    <div><span class="legend-dot" style="background:#EF4444;"></span>Melanggar <b>{summary['total_melanggar']}</b></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('<div class="side-panel-header">AKTIVITAS VERIFIKASI TERKINI</div>', unsafe_allow_html=True)
        recent_feed = st.empty()
        
        def render_recent_feed():
            recent = db_manager.get_attendance_logs(limit=5)
            if not recent:
                recent_feed.markdown("""
                <div style="text-align: center; padding: 24px 10px; color: #94A3B8; font-size: 0.82rem; background: #F8FAFC; border: 1px dashed #E2E8F0; border-radius: 12px;">
                    Belum ada riwayat verifikasi hari ini.
                </div>
                """, unsafe_allow_html=True)
                return
            
            mask_short = {"masked_face": "😷 Masker benar", "unmasked_face": "🙂 Tanpa masker", "incorrectly_masked_face": "⚠️ Masker melorot"}
            feed_html = ""
            for r in recent:
                is_patuh = (r["compliance"] == "PATUH")
                t_str = r["timestamp"].split(" ")[-1] if " " in r["timestamp"] else r["timestamp"]
                d_str = r["timestamp"].split(" ")[0] if " " in r["timestamp"] else ""
                snap_uri = thumb_data_uri(r.get("snapshot_path"), 72, db_manager.SNAPSHOTS_DIR)
                if snap_uri:
                    avatar_html = f'<img class="feed-thumb" src="{snap_uri}">'
                else:
                    avatar_html = (
                        '<div class="feed-thumb" style="background: #F1F5F9; display: flex; '
                        f'align-items: center; justify-content: center; font-size: 0.9rem;">{"👤" if is_patuh else "⚠️"}</div>'
                    )
                feed_html += f"""
                <div class="feed-card-item">
                    <div style="display: flex; align-items: center; gap: 10px; min-width: 0;">
                        {avatar_html}
                        <div style="min-width: 0;">
                            <div style="font-weight: 800; font-size: 0.83rem; color: #0F172A; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{esc(r['name'])}</div>
                            <div style="font-size: 0.70rem; color: #64748B; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">{esc(mask_short.get(r['mask_status'], r['mask_status']))} • {esc(t_str)}</div>
                        </div>
                    </div>
                    <div style="text-align:right; flex-shrink:0;">
                        <span class="chip {'chip-ok' if is_patuh else 'chip-bad'}">{esc(r['compliance'])}</span>
                        <div style="font-size:0.64rem; color:#94A3B8; margin-top:4px;">{esc(d_str)}</div>
                    </div>
                </div>
                """
            recent_feed.markdown(feed_html, unsafe_allow_html=True)
            
        render_recent_feed()

    # Kontrol State Streaming
    if stop_btn:
        st.session_state.streaming = False
        st.rerun()
    if start_btn:
        if chosen_source == SRC_CAMERA:
            st.session_state.streaming = False
            with st.spinner("Memindai kamera yang terhubung..."):
                available_cams = scan_cameras()
            if not available_cams:
                status_banner.error("❌ Tidak ada kamera yang terdeteksi. Pastikan webcam terpasang dan tidak sedang dipakai aplikasi lain, atau gunakan opsi Upload Video.")
            elif len(available_cams) == 1:
                _start_camera_stream(available_cams[0])
            else:
                camera_picker_dialog(available_cams)
        else:
            st.session_state.streaming = True

    # Streaming Loop Berperforma Tinggi & Ringan
    if st.session_state.streaming:
        cap = None
        temp_file = None

        if chosen_source == SRC_DEMO:
            if demo_video_path.exists():
                cap = cv2.VideoCapture(str(demo_video_path))
                status_banner.info(f"▶️ Streaming Aktif: Memutar demo `{demo_video_path.name}`")
            else:
                st.error("File demo tidak ditemukan.")
                st.session_state.streaming = False
        elif chosen_source == SRC_UPLOAD:
            if uploaded_video:
                temp_file = ROOT_DIR / "attendance_web" / f"temp_{uploaded_video.name}"
                with open(temp_file, "wb") as f:
                    f.write(uploaded_video.read())
                cap = cv2.VideoCapture(str(temp_file))
                status_banner.info(f"▶️ Streaming Aktif: Memutar `{uploaded_video.name}`")
            else:
                st.warning("Silakan unggah video terlebih dahulu.")
                st.session_state.streaming = False
        elif chosen_source == SRC_CAMERA:
            cam_idx = st.session_state.camera_index
            cam_name = st.session_state.camera_name or f"Kamera index {cam_idx}"
            if cam_idx is None:
                status_banner.warning("Klik tombol **Mulai Pemantauan** untuk memilih kamera terlebih dahulu.")
                st.session_state.streaming = False
            else:
                cap = open_camera(cam_idx)
                if not cap.isOpened():
                    cap.release()
                    cap = None
                    status_banner.error(f"❌ Kamera **{cam_name}** tidak bisa dibuka. Mungkin kamera sedang dipakai aplikasi lain (mis. OBS, Zoom, TikTok Live Studio) atau sudah dicabut. Tutup aplikasi tersebut lalu klik Mulai Pemantauan lagi.")
                    st.session_state.streaming = False
                else:
                    status_banner.info(f"▶️ Mengakses kamera **{cam_name}**. Tekan tombol 'Hentikan' untuk selesai.")

        if cap is not None and cap.isOpened():
            # Resolusi 640x480 optimal: ringan, cepat, dan hemat beban GPU
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            registered_users = db_manager.get_all_users()
            face_engine.tracks = []
            is_live_camera = chosen_source == SRC_CAMERA
            failed_reads = 0
            camera_lost = False
            if is_live_camera:
                src_label = st.session_state.camera_name or "Kamera"
            elif chosen_source == SRC_UPLOAD and uploaded_video is not None:
                src_label = uploaded_video.name
            else:
                src_label = chosen_source
            fps_ema = 0.0
            t_prev = time.time()
            frame_no = 0
            logged_this_run = 0
            
            # try/finally: kamera & file sementara SELALU dilepas, termasuk saat tombol
            # Hentikan / ganti menu memicu rerun Streamlit di tengah loop.
            try:
                while cap.isOpened() and st.session_state.streaming:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        if not is_live_camera:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        # Toleransi frame gagal sesaat (pemanasan kamera / USB tersendat)
                        failed_reads += 1
                        if failed_reads >= 30:
                            camera_lost = True
                            break
                        time.sleep(0.03)
                        continue
                    failed_reads = 0
                    
                    # Pipeline AI Cepat & Ringan dengan Batched FP16 Inference & Tracking
                    annotated_frame, events = face_engine.process_frame(
                        frame, 
                        registered_users=registered_users, 
                        conf_threshold=conf_slider,
                        distance_threshold=dist_slider
                    )
                
                    # Catat Presensi
                    for ev in events:
                        name = ev["name"]
                        ident = ev["identifier"]
                        comp = ev["compliance"]
                        status_mask = ev["mask_status"]
                        conf = ev["confidence"]
                        crop_img = ev["crop"]
                        user_id = ev["user_id"]
                    
                        if name != "Tamu / Belum Terdaftar" and ident != "Unknown" and user_id is not None:
                            now_ts = time.time()
                            last_ts = st.session_state.attendance_cooldown.get(ident, 0)
                            cooldown_secs = float(cooldown_mins) * 60.0
                        
                            # Dual-Layer Anti-Spam: Cek in-memory session dan database
                            if (now_ts - last_ts) >= cooldown_secs:
                                if db_manager.can_attend(ident, cooldown_minutes=cooldown_mins):
                                    st.session_state.attendance_cooldown[ident] = now_ts
                                    now_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                    snap_name = f"{ident}_{now_stamp}.jpg"
                                    snap_path = db_manager.SNAPSHOTS_DIR / snap_name
                                    cv2.imwrite(str(snap_path), crop_img)
                                
                                    db_manager.record_attendance(
                                        name=name,
                                        identifier=ident,
                                        mask_status=status_mask,
                                        compliance=comp,
                                        confidence=conf,
                                        snapshot_path=str(snap_path),
                                        user_id=user_id
                                    )
                                    st.toast(f"✅ Presensi Berhasil: {name} ({comp})", icon="🎉")
                                    logged_this_run += 1
                                    render_recent_feed()
                
                    # Web Streaming Super Ringan: Kompresi JPEG in-memory (hemat bandwidth WebSocket 90%+)
                    _, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    video_screen.image(jpeg_buf.tobytes())
                    
                    # Status bar live (FPS, jumlah wajah, kepatuhan di frame)
                    now_t = time.time()
                    inst_fps = 1.0 / max(1e-3, now_t - t_prev)
                    t_prev = now_t
                    fps_ema = inst_fps if fps_ema == 0 else (0.85 * fps_ema + 0.15 * inst_fps)
                    frame_no += 1
                    if frame_no % 8 == 1:
                        n_faces = len(events)
                        n_ok = sum(1 for e in events if e["compliance"] == "PATUH")
                        n_bad = n_faces - n_ok
                        status_banner.markdown(f"""
                        <div class="live-statusbar">
                            <span class="stat live"><span class="pill-dot live"></span>LIVE</span>
                            <span class="stat">🎥 {esc(src_label)}</span>
                            <span class="stat">⚡ {fps_ema:.1f} FPS</span>
                            <span class="stat">🙂 {n_faces} wajah</span>
                            <span class="stat ok">✅ {n_ok} patuh</span>
                            <span class="stat" style="background:#FEF2F2; color:#B91C1C;">⛔ {n_bad} melanggar</span>
                            <span class="stat">📝 {logged_this_run} presensi baru</span>
                        </div>
                        """, unsafe_allow_html=True)
                    time.sleep(0.01)
            finally:
                face_engine.tracks = []
                cap.release()
                if temp_file and temp_file.exists():
                    try:
                        temp_file.unlink()
                    except Exception:
                        pass
            
            if camera_lost:
                status_banner.error("❌ Kamera berhenti mengirim gambar (dicabut atau dipakai aplikasi lain). Klik Mulai Pemantauan untuk mencoba lagi.")
            else:
                status_banner.success("⏹️ Pemantauan video selesai.")
            st.session_state.streaming = False
            

# ------------------------------------------------------------------------------
# VIEW 2: REGISTRASI ANGGOTA
# ------------------------------------------------------------------------------
elif "Registrasi Anggota" in nav_selection:
    ss = st.session_state
    users_all = db_manager.get_all_users()
    user_by_id = {u["id"]: u for u in users_all}

    MODE_NEW = "➕ Anggota Baru"
    MODE_ENRICH = "🖼️ Tambah Foto Anggota"
    SRC_LIVE = "📷 Kamera Live"
    SRC_FILE = "📁 Upload Foto"
    POSES = [
        ("Depan", "Tatap kamera lurus, tanpa masker"),
        ("Kiri", "Menoleh sedikit ke kiri"),
        ("Kanan", "Menoleh sedikit ke kanan"),
    ]
    MAX_SHOTS = 5

    # ---------------- State registrasi ----------------
    ss.setdefault("reg_shots", [])          # [{"jpg": bytes, "assess": dict, "pose": str}]
    ss.setdefault("reg_cam_on", False)
    ss.setdefault("reg_form_ver", 0)
    ss.setdefault("reg_upl_ver", 0)
    ss.setdefault("reg_override_for", None)
    ss.setdefault("reg_flash", None)
    ss.setdefault("reg_capture_msg", None)
    ss.setdefault("reg_upload_errors", [])
    ss.setdefault("reg_mode_ctl", MODE_NEW)
    ss.setdefault("reg_src_ctl", SRC_LIVE)

    def _go_enrich(uid):
        ss["reg_mode_ctl"] = MODE_ENRICH
        ss["reg_enrich_user"] = uid
        ss.reg_override_for = None

    def _remove_shot(i):
        if 0 <= i < len(ss.reg_shots):
            ss.reg_shots.pop(i)
        ss.reg_override_for = None

    def _clear_shots():
        ss.reg_shots = []
        ss.reg_override_for = None
        ss.reg_capture_msg = None
        ss.reg_upload_errors = []

    def _capture_from_camera():
        """Callback tombol Ambil Foto: dijalankan sebelum halaman digambar ulang,
        sehingga panduan pose & galeri langsung ter-update."""
        frame = ss.get("reg_last_frame")
        if frame is None:
            ss.reg_capture_msg = ("error", "Kamera belum siap. Tunggu gambar muncul lalu coba lagi.")
            return
        n_now = len(ss.reg_shots)
        pose_label = POSES[n_now][0] if n_now < len(POSES) else "Ekstra"
        ok_shot, msg_shot = _add_shot(frame.copy(), pose_label)
        if ok_shot:
            ss.reg_capture_msg = ("success", f"Foto pose **{pose_label}** tersimpan ({len(ss.reg_shots)}/{MAX_SHOTS}).")
            st.toast(f"📸 Pose {pose_label} tersimpan", icon="✅")
        else:
            ss.reg_capture_msg = ("error", f"Foto ditolak: {msg_shot}")

    def _add_shot(img_bgr, pose_label):
        """Nilai kualitas foto, lalu simpan jika lolos. Mengembalikan (ok, pesan)."""
        if len(ss.reg_shots) >= MAX_SHOTS:
            return False, f"Maksimal {MAX_SHOTS} foto. Hapus salah satu foto dulu."
        assess = face_engine.assess_enrollment_image(img_bgr)
        if not assess["ok"]:
            return False, assess["reason"]
        ok_enc, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok_enc:
            return False, "Gagal menyimpan foto."
        thumb_bytes = buf.tobytes()
        if assess.get("bbox") is not None:
            face_sq = face_engine.crop_face_square(img_bgr, assess["bbox"], margin=0.30)
            if face_sq is not None and face_sq.size > 0:
                face_sq = cv2.resize(face_sq, (220, 220), interpolation=cv2.INTER_AREA)
                ok_t, tb = cv2.imencode(".jpg", face_sq, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if ok_t:
                    thumb_bytes = tb.tobytes()
        ss.reg_shots.append({"jpg": buf.tobytes(), "thumb": thumb_bytes, "assess": assess, "pose": pose_label})
        ss.reg_override_for = None
        return True, "Foto diterima."

    page_header(
        "👤", "Registrasi Biometrik Anggota",
        "Daftarkan anggota lewat kamera live atau upload foto. AI membangun galeri template wajah (normal, mirror, & masker sintetis).",
        f'<span class="pill pill-blue">👥 {len(users_all)} anggota</span>' + hw_pill(),
    )

    col_form, col_dir = st.columns([11, 8], gap="large")
    cam_preview_slot = None
    live_selected_cam = None

    # ======================================================================
    # KOLOM KIRI: ALUR PENDAFTARAN
    # ======================================================================
    with col_form:
        if ss.reg_flash:
            st.success(ss.reg_flash)
            ss.reg_flash = None

        reg_mode = st.segmented_control("Mode Registrasi", [MODE_NEW, MODE_ENRICH], key="reg_mode_ctl", label_visibility="collapsed")
        if reg_mode is None:
            reg_mode = MODE_NEW
        is_new = reg_mode == MODE_NEW

        # ---------------- LANGKAH 1: IDENTITAS ----------------
        with st.container(border=True, key="card_step1"):
            if is_new:
                section_title(1, "Identitas Anggota", "Data yang akan muncul di presensi & laporan")
                fv = ss.reg_form_ver
                c_n, c_i = st.columns(2)
                with c_n:
                    r_name = st.text_input("Nama Lengkap *", placeholder="Contoh: Muhammad Lukman", key=f"reg_name_{fv}")
                with c_i:
                    r_id = st.text_input("NIM / NIP / ID *", placeholder="Contoh: 41524010017", key=f"reg_id_{fv}")
                r_role = st.selectbox(
                    "Peran / Jabatan",
                    ["Mahasiswa", "Dosen Pengampu", "Asisten Laboratorium", "Tenaga Kependidikan", "Tamu VIP"],
                    key=f"reg_role_{fv}",
                )
                target_user = None
            else:
                section_title(1, "Pilih Anggota", "Foto baru akan menambah galeri template anggota ini")
                if not users_all:
                    st.info("Belum ada anggota terdaftar. Gunakan mode **Anggota Baru** terlebih dahulu.")
                    target_user = None
                else:
                    ids = [u["id"] for u in users_all]
                    if ss.get("reg_enrich_user") not in ids:
                        ss["reg_enrich_user"] = ids[0]
                    sel_id = st.selectbox(
                        "Anggota",
                        ids,
                        format_func=lambda i: f"{user_by_id[i]['name']}  •  {user_by_id[i]['identifier']}",
                        key="reg_enrich_user",
                    )
                    target_user = user_by_id.get(sel_id)
                    if target_user:
                        emb_t = target_user.get("embedding")
                        n_t = len(emb_t) if isinstance(emb_t, list) and emb_t and isinstance(emb_t[0], list) else (1 if emb_t else 0)
                        st.caption(f"Saat ini memiliki **{n_t} template** biometrik • Peran: {target_user['role']}")

        # ---------------- LANGKAH 2: FOTO WAJAH ----------------
        with st.container(border=True, key="card_step2"):
            section_title(2, "Foto Wajah", "Ambil 3 pose lewat kamera (disarankan) atau upload foto")
            src_choice = st.segmented_control("Sumber Foto", [SRC_LIVE, SRC_FILE], key="reg_src_ctl", label_visibility="collapsed")
            if src_choice is None:
                src_choice = SRC_LIVE
            if src_choice != SRC_LIVE:
                ss.reg_cam_on = False

            n_shots = len(ss.reg_shots)

            if src_choice == SRC_LIVE:
                # Panduan pose
                steps_html = ""
                for i, (p_name, p_desc) in enumerate(POSES):
                    cls = "done" if i < n_shots else ("active" if i == n_shots else "")
                    mark = "✓ " if i < n_shots else f"{i + 1}. "
                    steps_html += f'<div class="pose-step {cls}"><b>{mark}{p_name}</b>{p_desc}</div>'
                st.markdown(f'<div class="pose-guide">{steps_html}</div>', unsafe_allow_html=True)

                cams = list_cameras_cached()
                cam_idx_list = [c["index"] for c in cams]
                cam_names = {c["index"]: c["name"] for c in cams}

                def _on_reg_cam_change():
                    ss.reg_capture_msg = None
                    new_name = cam_names.get(ss.get("reg_cam_sel"))
                    if new_name:
                        ss.saved_camera_name = new_name
                        save_settings({"camera_name": new_name})

                cc1, cc2 = st.columns([5, 1.4])
                with cc1:
                    if cams:
                        if ss.get("reg_cam_sel") not in cam_idx_list:
                            saved_cam = ss.get("saved_camera_name")
                            match_idx = [c["index"] for c in cams if saved_cam and c["name"] == saved_cam]
                            ss["reg_cam_sel"] = match_idx[0] if match_idx else cam_idx_list[0]
                        live_selected_cam = st.selectbox(
                            "Kamera",
                            cam_idx_list,
                            format_func=lambda i: f"{cam_names.get(i, 'Kamera')}  (index {i})",
                            key="reg_cam_sel",
                            label_visibility="collapsed",
                            on_change=_on_reg_cam_change,
                        )
                    else:
                        st.warning("Tidak ada kamera terdeteksi. Colok webcam lalu klik 🔄.")
                with cc2:
                    if st.button("🔄 Pindai", key="reg_rescan", help="Pindai ulang kamera yang terhubung",
                                 disabled=ss.reg_cam_on, width="stretch"):
                        list_cameras_cached(force=True)
                        st.rerun()

                bc1, bc2 = st.columns(2)
                if not ss.reg_cam_on:
                    with bc1:
                        if st.button("▶️ Nyalakan Kamera", key="reg_cam_start", type="primary",
                                     disabled=not cams, width="stretch"):
                            ss.reg_cam_on = True
                            ss.reg_capture_msg = None
                            st.rerun()
                    with bc2:
                        st.button("📸 Ambil Foto", key="reg_capture_disabled", disabled=True, width="stretch")
                else:
                    pose_no = min(n_shots, len(POSES))
                    cap_label = f"📸 Ambil Foto • {POSES[pose_no][0]}" if n_shots < len(POSES) else "📸 Ambil Foto Ekstra"
                    with bc1:
                        st.button(cap_label, key="reg_capture", type="primary", on_click=_capture_from_camera,
                                  disabled=n_shots >= MAX_SHOTS, width="stretch")
                    with bc2:
                        if st.button("⏹️ Matikan Kamera", key="reg_cam_stop", width="stretch"):
                            ss.reg_cam_on = False
                            st.rerun()

                if ss.reg_capture_msg:
                    kind, text = ss.reg_capture_msg
                    (st.success if kind == "success" else st.error)(text)

                gallery_box = st.container()
                with st.container(key="reg_viewport"):
                    cam_preview_slot = st.empty()
                if not ss.reg_cam_on:
                    cam_preview_slot.markdown("""
                    <div class="monitor-screen" style="min-height:320px;">
                        <span class="corner tl"></span><span class="corner tr"></span>
                        <span class="corner bl"></span><span class="corner br"></span>
                        <div class="monitor-icon">📷</div>
                        <div class="monitor-title">Kamera belum menyala</div>
                        <div class="monitor-sub">Klik <b style="color:#E2E8F0;">Nyalakan Kamera</b>. Kotak wajah berubah
                        <b style="color:#4ADE80;">hijau</b> saat posisi &amp; cahaya sudah pas, lalu klik <b style="color:#E2E8F0;">Ambil Foto</b>.</div>
                        <div class="monitor-chip">💡 Lepas masker &amp; kacamata gelap untuk foto pertama</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                uploads = st.file_uploader(
                    "Upload foto wajah (boleh lebih dari satu)",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key=f"reg_upl_{ss.reg_upl_ver}",
                    help="Foto wajah jelas, satu orang per foto. Foto pertama sebaiknya tanpa masker.",
                )
                if uploads:
                    errors = []
                    with st.spinner("Memeriksa kualitas foto..."):
                        for up in uploads:
                            img_up = face_engine.decode_image(up.getvalue())
                            if img_up is None:
                                errors.append((up.name, "Berkas bukan gambar yang valid."))
                                continue
                            ok_up, msg_up = _add_shot(img_up, "Upload")
                            if not ok_up:
                                errors.append((up.name, msg_up))
                    ss.reg_upload_errors = errors
                    ss.reg_upl_ver += 1   # kosongkan uploader; foto pindah ke galeri di bawah
                    st.rerun()
                if ss.reg_upload_errors:
                    st.error("Beberapa foto ditolak:\n\n" + "\n".join(f"- **{n}**: {m}" for n, m in ss.reg_upload_errors))
                    if st.button("Tutup pesan", key="reg_close_err"):
                        ss.reg_upload_errors = []
                        st.rerun()

                gallery_box = st.container()

            # ---------------- Galeri foto terkumpul ----------------
            n_shots = len(ss.reg_shots)
            if n_shots:
                with gallery_box:
                    gh1, gh2 = st.columns([4, 1.3])
                    with gh1:
                        st.markdown(f"<div style='font-weight:800; font-size:0.86rem; margin:6px 0 4px 0;'>Foto terkumpul ({n_shots}/{MAX_SHOTS})</div>", unsafe_allow_html=True)
                    with gh2:
                        st.button("Reset semua", key="reg_clear_shots", on_click=_clear_shots, width="stretch")
                    g_cols = st.columns(MAX_SHOTS)
                    for i, shot in enumerate(ss.reg_shots):
                        a = shot["assess"]
                        score = int(a.get("score", 0))
                        if score >= 85:
                            badge = f'<span class="mini-badge mini-green">✓ Bagus {score}</span>'
                        elif score >= 65:
                            badge = f'<span class="mini-badge mini-amber">Cukup {score}</span>'
                        else:
                            badge = f'<span class="mini-badge mini-amber">Kurang {score}</span>'
                        mask_txt = "Tanpa masker" if a.get("cls_id") == 1 else "Bermasker"
                        warn_html = "".join(f"<div style='color:#B45309;'>⚠ {esc(w)}</div>" for w in a.get("warnings", [])[:1])
                        with g_cols[i]:
                            st.image(shot.get("thumb", shot["jpg"]), width=110)
                            st.markdown(
                                f"<div class='shot-meta'><b>{esc(shot['pose'])}</b> • {mask_txt}<br>{badge}{warn_html}</div>",
                                unsafe_allow_html=True,
                            )
                            st.button("✕ Hapus", key=f"reg_rm_{i}_{len(ss.reg_shots)}", on_click=_remove_shot, args=(i,), width="stretch")
                    if n_shots < len(POSES):
                        st.caption(f"💡 Disarankan {len(POSES)} foto (depan, kiri, kanan) agar pengenalan lebih akurat. Minimal 1 foto.")

        # ---------------- LANGKAH 3: SIMPAN ----------------
        with st.container(border=True, key="card_step3"):
            section_title(3, "Simpan Biometrik", "AI mengekstrak ±7 template per foto (FaceNet 512-D)")
            n_shots = len(ss.reg_shots)
            override_key = ("new", ss.reg_form_ver) if is_new else ("enrich", target_user["id"] if target_user else None)
            allow_override = False
            if ss.reg_override_for == override_key:
                st.warning(ss.get("reg_override_msg", ""))
                allow_override = st.checkbox(
                    "Saya sudah memeriksa dan tetap ingin menyimpan" if not is_new else "Saya yakin ini orang yang berbeda, tetap daftarkan",
                    key=f"reg_override_cb_{ss.reg_form_ver}",
                )
            set_profile = False
            if not is_new and target_user:
                set_profile = st.checkbox("Jadikan foto terbaik sebagai foto profil baru", key="reg_set_profile")

            btn_label = "💾 Daftarkan Anggota" if is_new else (f"💾 Simpan ke Profil {target_user['name']}" if target_user else "💾 Simpan")
            submit_reg = st.button(btn_label, key="reg_submit", type="primary", width="stretch",
                                   disabled=(n_shots == 0 or (not is_new and target_user is None)))
            if n_shots == 0:
                st.caption("Ambil atau upload minimal 1 foto wajah untuk melanjutkan.")

            if submit_reg:
                # Foto terbaik (tanpa masker & skor tertinggi) diletakkan pertama → jadi foto profil & acuan cek duplikat
                ordered = sorted(
                    ss.reg_shots,
                    key=lambda s_: (s_["assess"].get("cls_id") == 1, s_["assess"].get("score", 0)),
                    reverse=True,
                )
                errors_v = []
                if is_new:
                    name_v = (r_name or "").strip()
                    id_v = (r_id or "").strip()
                    if not name_v:
                        errors_v.append("Nama lengkap wajib diisi.")
                    if not id_v:
                        errors_v.append("NIM / ID wajib diisi.")
                    elif any(u["identifier"].strip().lower() == id_v.lower() for u in users_all):
                        errors_v.append(f"NIM / ID **{id_v}** sudah terdaftar. Gunakan mode *Tambah Foto Anggota* untuk menambah foto.")
                if errors_v:
                    st.error("\n\n".join(errors_v))
                else:
                    with st.spinner("Mengekstrak biometrik wajah..."):
                        ok_e, templates, best_crop, msg_e = face_engine.enroll_face_id_multishot([s_["jpg"] for s_ in ordered])
                    if not ok_e or not templates:
                        st.error(f"❌ Registrasi gagal: {msg_e}")
                    else:
                        base_emb = templates[0]
                        blocked = False
                        if is_new and users_all and not allow_override:
                            dup_user, dup_d = face_engine.match_face(base_emb, users_all, mask_status="unmasked_face",
                                                                     distance_threshold=float(ss.get("set_dist", DEFAULT_DISTANCE_THRESHOLD)))
                            if dup_user is not None:
                                blocked = True
                                ss.reg_override_for = override_key
                                ss.reg_override_msg = (
                                    f"⚠️ Wajah ini sangat mirip dengan anggota terdaftar **{dup_user['name']}** "
                                    f"({dup_user['identifier']}, jarak {dup_d:.2f}).\n\n"
                                    "Jika ingin menambah foto anggota tersebut, gunakan mode **Tambah Foto Anggota**. "
                                    "Jika memang orang berbeda, centang konfirmasi di bawah lalu klik simpan lagi."
                                )
                                st.rerun()
                        if not is_new and target_user and not allow_override:
                            t_emb = target_user.get("embedding")
                            if t_emb:
                                t_mat = np.array(t_emb if isinstance(t_emb[0], list) else [t_emb], dtype=np.float32)
                                d_min = float(np.min(np.linalg.norm(t_mat - np.array(base_emb, dtype=np.float32), axis=1)))
                                base_unmasked = ordered[0]["assess"].get("cls_id") == 1
                                mismatch_limit = 0.90 if base_unmasked else 0.95
                                if d_min > mismatch_limit:
                                    blocked = True
                                    ss.reg_override_for = override_key
                                    ss.reg_override_msg = (
                                        f"⚠️ Wajah pada foto kurang mirip dengan **{target_user['name']}** (jarak {d_min:.2f}). "
                                        "Pastikan anggota yang dipilih sudah benar. Centang konfirmasi di bawah jika tetap ingin menyimpan."
                                    )
                                    st.rerun()

                        if not blocked:
                            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            if is_new:
                                file_dest = db_manager.REGISTERED_FACES_DIR / f"{safe_filename(name_v)}_{safe_filename(id_v)}.jpg"
                                if best_crop is not None:
                                    cv2.imwrite(str(file_dest), best_crop)
                                else:
                                    file_dest.write_bytes(ordered[0]["jpg"])
                                ok_db, msg_db = db_manager.add_user(name=name_v, identifier=id_v, role=r_role,
                                                                    photo_path=str(file_dest), embedding=templates)
                                if ok_db:
                                    ss.reg_flash = f"🎉 **{name_v}** berhasil didaftarkan dengan {len(templates)} template biometrik dari {len(ordered)} foto."
                                    ss.reg_form_ver += 1
                                    _clear_shots()
                                    ss.reg_cam_on = False
                                    st.rerun()
                                else:
                                    st.error(f"❌ Gagal menyimpan ke database: {msg_db}")
                            else:
                                new_photo = None
                                if set_profile and best_crop is not None:
                                    new_photo = db_manager.REGISTERED_FACES_DIR / f"{safe_filename(target_user['name'])}_{safe_filename(target_user['identifier'])}_{stamp}.jpg"
                                    cv2.imwrite(str(new_photo), best_crop)
                                if db_manager.append_user_embedding(target_user["id"], templates, str(new_photo) if new_photo else None):
                                    ss.reg_flash = f"🎉 {len(templates)} template baru ditambahkan ke profil **{target_user['name']}**."
                                    _clear_shots()
                                    ss.reg_cam_on = False
                                    st.rerun()
                                else:
                                    st.error("❌ Gagal memperbarui data anggota di database.")

    # ======================================================================
    # KOLOM KANAN: DIREKTORI ANGGOTA
    # ======================================================================
    with col_dir:
        section_title(None, "Direktori Anggota", f"{len(users_all)} anggota terverifikasi")
        if not users_all:
            st.markdown("""
            <div style="text-align: center; padding: 48px 16px; background: #F8FAFC; border: 1.5px dashed #CBD5E1; border-radius: 14px; color: #64748B;">
                <div style="font-size: 2.2rem; margin-bottom: 8px;">👥</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: #0F172A; margin-bottom: 4px;">Belum Ada Anggota</div>
                <div style="font-size: 0.82rem; color: #64748B; max-width: 320px; margin: 0 auto;">
                    Daftarkan anggota pertama lewat formulir di sebelah kiri.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            q = st.text_input("Cari anggota", placeholder="🔍  Cari nama atau NIM...", label_visibility="collapsed", key="reg_search")
            shown = users_all
            if q:
                ql = q.lower().strip()
                shown = [u for u in users_all if ql in u["name"].lower() or ql in u["identifier"].lower()]
                st.caption(f"{len(shown)} hasil untuk “{q}”")
            dir_box = st.container(height=640, border=False)
            with dir_box:
                if not shown:
                    st.caption("Tidak ada anggota yang cocok.")
                for u in shown:
                    u_emb = u.get("embedding")
                    is_multi = isinstance(u_emb, list) and len(u_emb) > 0 and isinstance(u_emb[0], list)
                    n_templates = len(u_emb) if is_multi else (1 if u_emb else 0)
                    if n_templates >= 14:
                        t_badge = f'<span class="mini-badge mini-green">● {n_templates} template</span>'
                    elif n_templates >= 2:
                        t_badge = f'<span class="mini-badge mini-slate">● {n_templates} template</span>'
                    else:
                        t_badge = f'<span class="mini-badge mini-amber">⚠ {n_templates} template</span>'
                    uri = thumb_data_uri(u.get("photo_path"), 96, db_manager.REGISTERED_FACES_DIR)
                    avatar = f'<img class="member-avatar" src="{uri}">' if uri else '<div class="member-avatar">👤</div>'
                    joined = str(u.get("created_at") or "")[:10]
                    with st.container(border=True, key=f"card_member_{u['id']}"):
                        m1, m2, m3 = st.columns([6, 1.25, 1.25], vertical_alignment="center")
                        with m1:
                            st.markdown(f"""
                            <div class="member-card">
                                {avatar}
                                <div style="min-width:0;">
                                    <div class="member-name">{esc(u['name'])}</div>
                                    <div class="member-meta"><code>{esc(u['identifier'])}</code> • {esc(u['role'])}</div>
                                    <div>{t_badge} <span class="mini-badge mini-slate">{esc(joined)}</span></div>
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                        with m2:
                            st.button("📸", key=f"enrich_{u['id']}", help=f"Tambah foto {u['name']} ({u['identifier']})",
                                      on_click=_go_enrich, args=(u["id"],))
                        with m3:
                            with st.popover("🗑️", help=f"Hapus {u['name']} ({u['identifier']})"):
                                st.markdown(f"Hapus **{u['name']}** ({u['identifier']})?")
                                st.caption("Foto & data biometrik akan dihapus permanen. Riwayat presensi tetap tersimpan.")
                                if st.button("Ya, hapus", key=f"del_{u['id']}", type="primary"):
                                    ok_del, msg_del = db_manager.delete_user(u["id"])
                                    if ok_del:
                                        if ss.get("reg_enrich_user") == u["id"]:
                                            ss.pop("reg_enrich_user", None)
                                        st.toast(f"{u['name']} dihapus.", icon="🗑️")
                                        st.rerun()
                                    else:
                                        st.error(msg_del)

    # ======================================================================
    # LOOP PREVIEW KAMERA REGISTRASI (dijalankan paling akhir agar semua widget sudah tampil)
    # ======================================================================
    if ss.reg_cam_on and cam_preview_slot is not None and live_selected_cam is not None:
        reg_cap = open_camera(live_selected_cam)
        if not reg_cap.isOpened():
            reg_cap.release()
            ss.reg_cam_on = False
            cam_preview_slot.error(
                f"❌ Kamera **{cam_names.get(live_selected_cam, live_selected_cam)}** tidak bisa dibuka. "
                "Mungkin sedang dipakai aplikasi lain (OBS, Zoom, TikTok Live Studio) atau sudah dicabut."
            )
        else:
            reg_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            reg_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            fails = 0
            frame_i = 0
            assess_live = {"ok": False, "reason": "Menyiapkan kamera...", "warnings": [], "bbox": None}
            n_now = len(ss.reg_shots)
            if n_now < len(POSES):
                hint_txt = f"Pose {n_now + 1}/{len(POSES)}: {POSES[n_now][1]}"
            else:
                hint_txt = "Pose ekstra (opsional): variasikan ekspresi / pencahayaan"
            try:
                while ss.reg_cam_on:
                    ret, frame = reg_cap.read()
                    if not ret or frame is None:
                        fails += 1
                        if fails >= 40:
                            ss.reg_cam_on = False
                            cam_preview_slot.error("❌ Kamera berhenti mengirim gambar. Klik Nyalakan Kamera untuk mencoba lagi.")
                            break
                        time.sleep(0.03)
                        continue
                    fails = 0
                    frame = cv2.flip(frame, 1)   # tampilan cermin (seperti kamera selfie)
                    ss.reg_last_frame = frame
                    # Penilaian kualitas: tiap frame di GPU, tiap 3 frame di CPU
                    if HAS_CUDA or frame_i % 3 == 0:
                        assess_live = face_engine.assess_enrollment_image(frame)
                    frame_i += 1
                    shown_frame = face_engine.draw_enrollment_overlay(frame, assess_live, hint_txt)
                    if shown_frame.shape[1] > 960:
                        scale = 960.0 / shown_frame.shape[1]
                        shown_frame = cv2.resize(shown_frame, (960, int(shown_frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                    _, jpg_live = cv2.imencode(".jpg", shown_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    cam_preview_slot.image(jpg_live.tobytes())
                    time.sleep(0.01)
            finally:
                reg_cap.release()


# ------------------------------------------------------------------------------
# VIEW 3: RIWAYAT PRESENSI & LAPORAN
# ------------------------------------------------------------------------------
elif "Riwayat Presensi" in nav_selection:
    page_header(
        "📊", "Riwayat Presensi & Audit Trail",
        "Rekap kehadiran, status kepatuhan masker, dan foto bukti verifikasi AI.",
        '<span class="pill pill-blue">🗄️ SQLite</span>' + hw_pill(),
    )
    
    # Filter Toolbar
    with st.container(border=True, key="card_hist_filter"):
        f_c1, f_c2, f_c3 = st.columns([4, 4, 2.4], gap="medium", vertical_alignment="bottom")
        with f_c1:
            st.session_state.setdefault("hist_date", None)
            f_date = st.date_input("Tanggal", key="hist_date", format="DD/MM/YYYY")
        with f_c2:
            f_comp = st.selectbox("Status Kepatuhan", ["Semua", "PATUH", "MELANGGAR"], key="hist_comp")
        with f_c3:
            def _reset_hist_filter():
                st.session_state["hist_date"] = None
                st.session_state["hist_comp"] = "Semua"
            st.button("🔄 Reset Filter", type="secondary", width="stretch", on_click=_reset_hist_filter)
            
    date_str = f_date.strftime("%Y-%m-%d") if f_date else None
    logs_data = db_manager.get_attendance_logs(date_filter=date_str, compliance_filter=f_comp, limit=1000)
    
    if not logs_data:
        st.markdown("""
        <div style="text-align: center; padding: 48px 16px; background: #F8FAFC; border: 1.5px dashed #CBD5E1; border-radius: 14px; color: #64748B; margin-top: 14px;">
            <div style="font-size: 2.2rem; margin-bottom: 8px;">📋</div>
            <div style="font-weight: 700; font-size: 0.95rem; color: #0F172A; margin-bottom: 4px;">Tidak Ada Riwayat Presensi</div>
            <div style="font-size: 0.82rem; color: #64748B; max-width: 320px; margin: 0 auto;">
                Belum ditemukan log kehadiran yang sesuai dengan filter tanggal atau status yang dipilih.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        df_raw = pd.DataFrame(logs_data)
        
        tot_shown = len(df_raw)
        tot_patuh_shown = int((df_raw["compliance"] == "PATUH").sum())
        tot_melanggar_shown = int((df_raw["compliance"] == "MELANGGAR").sum())
        uniq_people = df_raw["identifier"].fillna(df_raw["name"]).nunique()
        rate = (tot_patuh_shown / tot_shown * 100.0) if tot_shown else 0.0
        rate_color = "#10B981" if rate >= 75 else ("#F59E0B" if rate >= 50 else "#EF4444")
        
        st.markdown(f"""
        <div class="kpi-grid" style="grid-template-columns: repeat(4, 1fr); margin: 4px 0 16px 0;">
            <div class="kpi-card">
                <div class="kpi-icon ic-blue">🧾</div>
                <div><div class="kpi-label">Log Ditampilkan</div><div class="kpi-value">{tot_shown}</div><div class="kpi-sub">entri terverifikasi</div></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-icon ic-violet">👥</div>
                <div><div class="kpi-label">Personil Unik</div><div class="kpi-value">{uniq_people}</div><div class="kpi-sub">orang tercatat</div></div>
            </div>
            <div class="kpi-card">
                <div class="kpi-icon ic-green">✅</div>
                <div><div class="kpi-label">Patuh</div><div class="kpi-value" style="color:#15803D;">{tot_patuh_shown}</div><div class="kpi-sub">masker sesuai protokol</div></div>
            </div>
            <div class="kpi-card">
                <div class="ring" style="--p: {rate:.1f}; --c: {rate_color}; width:52px; height:52px;"><div class="ring-inner" style="width:40px; height:40px; font-size:0.72rem;">{rate:.0f}%</div></div>
                <div><div class="kpi-label">Pelanggaran</div><div class="kpi-value" style="color:#DC2626;">{tot_melanggar_shown}</div><div class="kpi-sub">tingkat kepatuhan {rate:.0f}%</div></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # ---------------- Grafik ----------------
        try:
            import altair as alt
            chart_df = df_raw.copy()
            chart_df["ts"] = pd.to_datetime(chart_df["timestamp"], errors="coerce")
            chart_df = chart_df.dropna(subset=["ts"])
            if date_str:
                chart_df["bucket"] = chart_df["ts"].dt.strftime("%H:00")
                chart_df["order"] = chart_df["ts"].dt.hour
                trend_title, trend_sub = "Aktivitas per Jam", f"Tanggal {f_date.strftime('%d/%m/%Y')}"
            else:
                chart_df["bucket"] = chart_df["ts"].dt.strftime("%d/%m")
                chart_df["order"] = chart_df["ts"].dt.strftime("%Y%m%d").astype(int)
                last_days = sorted(chart_df["order"].unique())[-14:]
                chart_df = chart_df[chart_df["order"].isin(last_days)]
                trend_title, trend_sub = "Tren Kehadiran Harian", "14 hari terakhir yang memiliki data"
            agg = chart_df.groupby(["bucket", "order", "compliance"]).size().reset_index(name="jumlah")
            bucket_order = agg.sort_values("order")["bucket"].drop_duplicates().tolist()
            
            trend_chart = (
                alt.Chart(agg)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("bucket:N", sort=bucket_order, title=None, scale=alt.Scale(paddingInner=0.45, paddingOuter=0.25), axis=alt.Axis(labelAngle=0, labelColor="#64748B", tickColor="#E2E8F0", domainColor="#E2E8F0")),
                    y=alt.Y("jumlah:Q", title=None, stack="zero", axis=alt.Axis(labelColor="#94A3B8", gridColor="#EEF1F6", domain=False, tickCount=5)),
                    color=alt.Color("compliance:N", title=None,
                                    scale=alt.Scale(domain=["PATUH", "MELANGGAR"], range=["#10B981", "#EF4444"]),
                                    legend=alt.Legend(orient="top", direction="horizontal", labelColor="#334155", symbolType="circle")),
                    order=alt.Order("compliance:N", sort="descending"),
                    tooltip=[alt.Tooltip("bucket:N", title="Waktu"), alt.Tooltip("compliance:N", title="Status"), alt.Tooltip("jumlah:Q", title="Jumlah")],
                )
                .properties(height=250, width="container", background="#FFFFFF")
                .configure_view(stroke=None)
                .configure(font="Plus Jakarta Sans, system-ui, sans-serif")
            )
            
            cat_map = {"masked_face": "Masker Benar", "unmasked_face": "Tanpa Masker", "incorrectly_masked_face": "Masker Melorot"}
            cat_df = df_raw["mask_status"].map(lambda x: cat_map.get(x, x)).value_counts().reset_index()
            cat_df.columns = ["kategori", "jumlah"]
            donut = (
                alt.Chart(cat_df)
                .mark_arc(innerRadius=62, outerRadius=100, cornerRadius=4, padAngle=0.015)
                .encode(
                    theta=alt.Theta("jumlah:Q"),
                    color=alt.Color("kategori:N", title=None,
                                    scale=alt.Scale(domain=["Masker Benar", "Tanpa Masker", "Masker Melorot"], range=["#10B981", "#EF4444", "#F59E0B"]),
                                    legend=alt.Legend(orient="bottom", direction="horizontal", labelColor="#334155", symbolType="circle")),
                    tooltip=[alt.Tooltip("kategori:N", title="Kategori"), alt.Tooltip("jumlah:Q", title="Jumlah")],
                )
                .properties(height=250, width="container", background="#FFFFFF")
                .configure_view(stroke=None)
                .configure(font="Plus Jakarta Sans, system-ui, sans-serif")
            )
            
            ch1, ch2 = st.columns([1.75, 1], gap="medium")
            with ch1:
                with st.container(border=True, key="card_chart_trend"):
                    section_title(None, trend_title, trend_sub)
                    st.altair_chart(trend_chart, theme=None)
            with ch2:
                with st.container(border=True, key="card_chart_cat"):
                    section_title(None, "Kategori Masker", "Distribusi deteksi pada data terfilter")
                    st.altair_chart(donut, theme=None)
        except Exception as chart_err:
            st.caption(f"Grafik tidak dapat ditampilkan: {chart_err}")
        
        section_title(None, "Detail Log Presensi", "Klik judul kolom untuk mengurutkan")
        label_map = {
            "masked_face": "Masker Benar",
            "unmasked_face": "Tanpa Masker",
            "incorrectly_masked_face": "Masker Melorot / Salah"
        }
        df_display = df_raw[["id", "timestamp", "name", "identifier", "mask_status", "compliance", "confidence"]].copy()
        df_display["mask_status"] = df_display["mask_status"].map(lambda x: label_map.get(x, x))
        df_display["compliance"] = df_display["compliance"].map(lambda c: ("✅ " if c == "PATUH" else "⛔ ") + str(c))
        df_display["confidence"] = df_display["confidence"].apply(lambda v: float(v) * 100 if v is not None else None)
        df_display["identifier"] = df_display["identifier"].fillna("-")
        df_display.columns = ["ID Log", "Waktu Presensi", "Nama Personil", "NIM / ID", "Kategori Masker", "Status Kepatuhan", "Keyakinan AI"]
        
        # Foto bukti (thumbnail) hanya untuk tampilan, tidak ikut diekspor ke CSV
        df_view = df_display.copy()
        no_img = (
            "data:image/svg+xml;base64,"
            + base64.b64encode(
                b'<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72"><rect width="72" height="72" rx="12" fill="#F1F5F9"/>'
                b'<circle cx="36" cy="28" r="11" fill="#CBD5E1"/><path d="M16 60c2-11 10-17 20-17s18 6 20 17z" fill="#CBD5E1"/></svg>'
            ).decode()
        )
        df_view.insert(0, "Bukti", [thumb_data_uri(pth, 72, db_manager.SNAPSHOTS_DIR) or no_img for pth in df_raw["snapshot_path"]])
        
        st.dataframe(
            df_view,
            width="stretch",
            hide_index=True,
            height=min(620, 42 + 46 * len(df_view)),
            row_height=44,
            column_config={
                "Bukti": st.column_config.ImageColumn("Bukti", width="small"),
                "ID Log": st.column_config.NumberColumn("ID", width="small"),
                "Keyakinan AI": st.column_config.ProgressColumn("Keyakinan AI", format="%.1f%%", min_value=0, max_value=100),
            },
        )
        
        df_export = df_display.copy()
        df_export["Status Kepatuhan"] = df_raw["compliance"]
        df_export["Keyakinan AI"] = df_display["Keyakinan AI"].map(lambda v: f"{v:.1f}%" if v is not None else "")
        csv_export = df_export.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Unduh Laporan Resmi (CSV / Excel)",
            data=csv_export,
            file_name=f"laporan_presensi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary"
        )
        

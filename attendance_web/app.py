"""Aplikasi Web Streamlit: Enterprise Smart Face Attendance & Mask Sentinel System
Pengembang: Lukman & Andika
Proyek: Tugas Besar Deep Learning - Masked Face Detection (MFD)
Arsitektur: YOLOv8 (Ultralytics) + FaceNet InceptionResnetV1 (CUDA Accelerated)
Desain UI: Modern SaaS Studio - Clean, Lightweight, High-Contrast & Responsive
"""

import sys
import time
from pathlib import Path
from datetime import datetime
import cv2
import pandas as pd
import torch
import streamlit as st

# Setup direktori root proyek
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from attendance_web import db_manager
from attendance_web.face_engine import FaceEngine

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
    
    /* Clean up default Streamlit chrome: Hilangkan Toolbar, Deploy, Running Status/Stop, & Menu Titik Tiga */
    [data-testid="stToolbar"],
    .stToolbar,
    header[data-testid="stHeader"] [data-testid="stToolbar"],
    #MainMenu, 
    [data-testid="stMainMenu"],
    .stDeployButton, 
    [data-testid="stDeployButton"],
    [data-testid="stToolbarActions"],
    [data-testid="stToolbarActionElement"],
    [data-testid="stStatusWidget"],
    .stStatusWidget,
    div[data-testid="stToolbar"] button,
    div[data-testid="stToolbar"] a,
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
    
    /* Radio Nav Items */
    div[data-testid="stRadio"] > div {
        gap: 4px !important;
    }
    div[data-testid="stRadio"] input {
        display: none !important;
    }
    div[data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] label {
        padding: 10px 14px !important;
        border-radius: 10px !important;
        cursor: pointer !important;
        transition: all 0.15s ease !important;
        display: flex !important;
        align-items: center !important;
        background: transparent !important;
        border: 1px solid transparent !important;
        margin: 0 !important;
    }
    div[data-testid="stRadio"] label p, div[data-testid="stRadio"] label span {
        color: #475569 !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }
    div[data-testid="stRadio"] label:hover {
        background: #F8FAFC !important;
    }
    div[data-testid="stRadio"] label:hover p {
        color: #0F172A !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background: #EFF6FF !important;
        border: 1px solid #BFDBFE !important;
    }
    div[data-testid="stRadio"] label:has(input:checked) p {
        color: #1D4ED8 !important;
        font-weight: 800 !important;
    }
    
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
            <div class="brand-text">SentinelAI</div>
            <div class="brand-subtitle">Smart Biometrics & Mask Studio</div>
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
    
    st.markdown("---")
    
    st.markdown('<div class="nav-category">KONFIGURASI AI</div>', unsafe_allow_html=True)
    with st.expander("⚙️ Kalibrasi Sensitivitas", expanded=False):
        conf_slider = st.slider("Confidence Deteksi Masker", 0.10, 0.90, 0.25, 0.05,
                                help="Ambang batas deteksi YOLOv8 (Rekomendasi: 0.25)")
        dist_slider = st.slider("Toleransi Jarak Biometrik", 0.30, 0.75, 0.48, 0.01,
                                help="Batas baku optimal FaceNet: 0.48 (otomatis adaptif hingga 0.80 saat personil memakai masker)")
        cooldown_mins = st.number_input("Cooldown Presensi (Menit)", 1, 60, 5)
        
    st.markdown('<div class="nav-category">STATUS KOMPUTASI</div>', unsafe_allow_html=True)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Mode"
    st.markdown(f"""
    <div class="hw-badge-card">
        <div style="font-weight: 700; color: #0F172A; margin-bottom: 2px;">⚡ {gpu_name}</div>
        <div>Model: <code>{Path(face_engine.yolo_path).name}</code></div>
        <div style="color: #10B981; font-weight: 700; margin-top: 4px;">● CUDA Engine Ready (30+ FPS)</div>
    </div>
    """, unsafe_allow_html=True)

# ==============================================================================
# 4. MAIN WORKSPACE CONTAINER
# ==============================================================================

# ------------------------------------------------------------------------------
# VIEW 1: LIVE MONITORING
# ------------------------------------------------------------------------------
if "Live Monitoring" in nav_selection:
    st.markdown("""
    <div class="main-workspace">
        <div class="workspace-header">
            <div>
                <h1 class="ws-title">Live Monitoring & Mask Protocol</h1>
                <div class="ws-sub">Sistem pengawasan deteksi spasial kepatuhan masker dan pencocokan biometrik presensi secara real-time.</div>
            </div>
            <div>
                <span class="status-badge">🟢 Sistem Aktif • CUDA Ready</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    col_viewport, col_side_analytics = st.columns([68, 32], gap="large")
    
    with col_viewport:
        demo_video_path = ROOT_DIR / "runs" / "detect" / "demo_webcam" / "0.avi"
        has_demo = demo_video_path.exists()
        
        src_list = ["Video Demo Bawaan (0.avi)", "Upload File Video Sendiri (.mp4, .avi)", "Live Kamera Fisik (Webcam Andika)"]
        if not has_demo:
            src_list.remove("Video Demo Bawaan (0.avi)")
            
        # Toolbar Rapi Sejajar
        t_col1, t_col2, t_col3 = st.columns([5, 3, 2])
        with t_col1:
            chosen_source = st.selectbox("Sumber Masukan Stream:", src_list, label_visibility="collapsed")
        with t_col2:
            start_btn = st.button("▶️ Mulai Pemantauan", type="primary", width="stretch")
        with t_col3:
            stop_btn = st.button("⏹️ Hentikan", type="secondary", width="stretch")
            
        uploaded_video = None
        if chosen_source == "Upload File Video Sendiri (.mp4, .avi)":
            uploaded_video = st.file_uploader("Pilih Berkas Video Uji:", type=["mp4", "avi", "mov", "mkv"])
            
        video_screen = st.empty()
        status_banner = st.empty()
        
        if not st.session_state.streaming:
            video_screen.markdown("""
            <div class="studio-viewport">
                <div class="studio-squircle">📹</div>
                <div style="font-size: 1.15rem; font-weight: 700; color: #0F172A; margin-bottom: 4px;">
                    Viewport Pemantauan Kamera Siap
                </div>
                <div style="font-size: 0.85rem; color: #64748B; max-width: 440px; line-height: 1.45; margin-bottom: 16px;">
                    Pilih sumber video pada toolbar di atas lalu klik tombol <b>Mulai Pemantauan</b> untuk menjalankan pipeline inferensi cerdas.
                </div>
                <div style="display: inline-flex; align-items: center; gap: 8px; background: #FFFFFF; border: 1px solid #E2E8F0; padding: 6px 14px; border-radius: 9999px; font-size: 0.78rem; font-weight: 600; color: #475569; box-shadow: 0 1px 2px rgba(0,0,0,0.03);">
                    ⚡ Akselerasi Hardware: NVIDIA RTX 3050 Laptop GPU
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_side_analytics:
        st.markdown('<div class="side-panel-header">RINGKASAN PRESENSI HARI INI</div>', unsafe_allow_html=True)
        summary = db_manager.get_today_summary()
        
        # 2 Kartu Metrik Sejajar
        st.markdown(f"""
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 12px;">
            <div class="stat-card">
                <div style="font-size: 0.70rem; font-weight: 800; color: #64748B; text-transform: uppercase;">HADIR UNIK</div>
                <div class="stat-val">{summary['total_present']}</div>
                <div style="font-size: 0.75rem; color: #94A3B8; font-weight: 500;">Personil</div>
            </div>
            <div class="stat-card">
                <div style="font-size: 0.70rem; font-weight: 800; color: #64748B; text-transform: uppercase;">TOTAL LOG</div>
                <div class="stat-val">{summary['total_logs']}</div>
                <div style="font-size: 0.75rem; color: #94A3B8; font-weight: 500;">Verifikasi AI</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Kartu Kepatuhan Masker
        pct = summary['patuh_pct']
        color_bar = "#10B981" if pct >= 75 else ("#F59E0B" if pct >= 50 else "#EF4444")
        st.markdown(f"""
        <div class="stat-card" style="margin-bottom: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-size: 0.70rem; font-weight: 800; color: #64748B; text-transform: uppercase;">KEPATUHAN MASKER</div>
                <div style="font-weight: 800; color: {color_bar}; font-size: 1.05rem;">{pct}%</div>
            </div>
            <div style="background: #E2E8F0; border-radius: 999px; height: 7px; overflow: hidden; margin: 8px 0;">
                <div style="background: {color_bar}; width: {pct}%; height: 100%; border-radius: 999px;"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #64748B;">
                <span>🟢 Patuh: <b>{summary['total_patuh']}</b></span>
                <span>🔴 Melanggar: <b>{summary['total_melanggar']}</b></span>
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
            
            feed_html = ""
            for r in recent:
                is_patuh = (r["compliance"] == "PATUH")
                badge_style = "background: #DCFCE7; color: #166534;" if is_patuh else "background: #FEE2E2; color: #991B1B;"
                t_str = r["timestamp"].split(" ")[-1] if " " in r["timestamp"] else r["timestamp"]
                
                feed_html += f"""
                <div class="feed-card-item">
                    <div style="display: flex; align-items: center; gap: 9px; min-width: 0;">
                        <div style="width: 28px; height: 28px; border-radius: 50%; background: #F1F5F9; display: flex; align-items: center; justify-content: center; font-size: 0.75rem;">
                            {'👤' if is_patuh else '⚠️'}
                        </div>
                        <div style="min-width: 0;">
                            <div style="font-weight: 700; font-size: 0.82rem; color: #0F172A; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                                {r['name']}
                            </div>
                            <div style="font-size: 0.70rem; color: #64748B;">
                                {t_str} • {r['identifier'] or '-'}
                            </div>
                        </div>
                    </div>
                    <span style="{badge_style} font-weight: 700; font-size: 0.68rem; padding: 3px 8px; border-radius: 6px;">
                        {r['compliance']}
                    </span>
                </div>
                """
            recent_feed.markdown(feed_html, unsafe_allow_html=True)
            
        render_recent_feed()

    # Kontrol State Streaming
    if start_btn:
        st.session_state.streaming = True
    if stop_btn:
        st.session_state.streaming = False
        st.rerun()

    # Streaming Loop Berperforma Tinggi & Ringan
    if st.session_state.streaming:
        cap = None
        temp_file = None
        
        if chosen_source == "Video Demo Bawaan (0.avi)":
            if demo_video_path.exists():
                cap = cv2.VideoCapture(str(demo_video_path))
                status_banner.info(f"▶️ Streaming Aktif: Memutar demo `{demo_video_path.name}`")
            else:
                st.error("File demo tidak ditemukan.")
                st.session_state.streaming = False
        elif chosen_source == "Upload File Video Sendiri (.mp4, .avi)":
            if uploaded_video:
                temp_file = ROOT_DIR / "attendance_web" / f"temp_{uploaded_video.name}"
                with open(temp_file, "wb") as f:
                    f.write(uploaded_video.read())
                cap = cv2.VideoCapture(str(temp_file))
                status_banner.info(f"▶️ Streaming Aktif: Memutar `{uploaded_video.name}`")
            else:
                st.warning("Silakan unggah video terlebih dahulu.")
                st.session_state.streaming = False
        elif chosen_source == "Live Kamera Fisik (Webcam Andika)":
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                status_banner.error("❌ Kamera fisik tidak terdeteksi. Pastikan webcam terpasang atau gunakan opsi Video Demo.")
                st.session_state.streaming = False
            else:
                status_banner.info("▶️ Mengakses Kamera Fisik. Tekan tombol 'Hentikan' untuk selesai.")

        if cap and cap.isOpened():
            # Resolusi 640x480 optimal: ringan, cepat, dan hemat beban GPU
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            registered_users = db_manager.get_all_users()
            face_engine.tracks = []
            
            while cap.isOpened() and st.session_state.streaming:
                ret, frame = cap.read()
                if not ret:
                    if chosen_source != "Live Kamera Fisik (Webcam Andika)":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        break
                        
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
                                render_recent_feed()
                
                # Web Streaming Super Ringan: Kompresi JPEG in-memory (hemat bandwidth WebSocket 90%+)
                _, jpeg_buf = cv2.imencode(".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                video_screen.image(jpeg_buf.tobytes())
                time.sleep(0.01)
                
            face_engine.tracks = []
            cap.release()
            if temp_file and temp_file.exists():
                try:
                    temp_file.unlink()
                except Exception:
                    pass
            status_banner.success("⏹️ Pemantauan video selesai.")
            st.session_state.streaming = False
            
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# VIEW 2: REGISTRASI ANGGOTA
# ------------------------------------------------------------------------------
elif "Registrasi Anggota" in nav_selection:
    st.markdown("""
    <div class="main-workspace">
        <div class="workspace-header">
            <div>
                <h1 class="ws-title">Registrasi Biometrik Anggota</h1>
                <div class="ws-sub">Daftarkan identitas personil baru dan unggah pasfoto untuk ekstraksi vektor wajah FaceNet (512 dimensi).</div>
            </div>
            <div>
                <span class="status-badge">👤 Direktori & Pendaftaran</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    col_reg_form, col_reg_dir = st.columns([5, 5], gap="large")
    
    with col_reg_form:
        st.markdown("<p style='font-size:0.92rem; font-weight:800; color:#0F172A; margin-bottom:8px;'>📝 Formulir Anggota Baru</p>", unsafe_allow_html=True)
        st.info("💡 **Tips Akurasi:** Unggah pasfoto **Wajah Normal (Tanpa Masker)**. Sistem AI otomatis mengekstrak *Multi-Template Gallery* (sudut normal, mirror, dan variasi masker sintetis) sehingga anggota langsung dikenali baik saat bermasker maupun saat melepas masker.")
        
        uploaded_photo = st.file_uploader(
            "Pilih Berkas Pasfoto Wajah (.jpg, .jpeg, .png):", 
            type=["jpg", "jpeg", "png"],
            help="Disarankan pasfoto wajah jelas menghadap ke depan dengan pencahayaan terang.", 
            key="reg_file_input"
        )
        
        if uploaded_photo is not None:
            c_prev1, c_prev2 = st.columns([1, 3])
            with c_prev1:
                st.image(uploaded_photo, width=95, caption="Preview Pasfoto")
            with c_prev2:
                st.markdown(f"""
                <div style='font-size:0.80rem; color:#475569; padding-top:8px;'>
                    <div style='font-weight:700; color:#0F172A; margin-bottom:2px;'>📁 {uploaded_photo.name}</div>
                    <div>Ukuran: <b>{uploaded_photo.size / 1024:.1f} KB</b></div>
                    <div style='color:#10B981; font-weight:700; margin-top:4px;'>● Berkas siap diekstrak biometrik FaceNet</div>
                </div>
                """, unsafe_allow_html=True)
        
        with st.form("form_register_member"):
            r_name = st.text_input("Nama Lengkap:*", placeholder="Contoh: Muhammad Lukman")
            r_id = st.text_input("Nomor Induk (NIM / NIP):*", placeholder="Contoh: 41524010017")
            r_role = st.selectbox("Peran / Jabatan:", ["Mahasiswa", "Dosen Pengampu", "Asisten Laboratorium", "Tenaga Kependidikan", "Tamu VIP"])
            
            submit_member = st.form_submit_button("💾 Daftarkan Anggota", type="primary", width="stretch")
            
        if submit_member:
            if not r_name.strip() or not r_id.strip() or not uploaded_photo:
                st.error("⚠️ Nama, NIM, dan Berkas Pasfoto Wajah wajib diisi lengkap!")
            else:
                with st.spinner("Mengekstrak biometrik wajah ke CUDA..."):
                    img_bytes = uploaded_photo.getvalue()
                    success, emb, face_crop, err_msg = face_engine.register_face_from_image(img_bytes)
                    
                    if not success or emb is None:
                        st.error(f"❌ Registrasi Ditolak: {err_msg}")
                    else:
                        clean_name = "".join(c for c in r_name if c.isalnum() or c in (" ", "_")).strip()
                        file_dest = db_manager.REGISTERED_FACES_DIR / f"{clean_name}_{r_id}.jpg"
                        
                        if face_crop is not None:
                            cv2.imwrite(str(file_dest), face_crop)
                        else:
                            with open(file_dest, "wb") as f:
                                f.write(img_bytes)
                                
                        ok_db, msg_db = db_manager.add_user(
                            name=r_name,
                            identifier=r_id,
                            role=r_role,
                            photo_path=str(file_dest),
                            embedding=emb
                        )
                        
                        if ok_db:
                            st.success(f"🎉 **Sukses!** {msg_db}")
                            if face_crop is not None:
                                crop_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
                                st.image(crop_rgb, caption="Potongan Wajah Terdaftar (FaceNet 512D)", width=110)
                            time.sleep(1)
                            st.rerun()
                        else:
                            st.error(f"❌ Gagal Simpan Database: {msg_db}")

    with col_reg_dir:
        st.markdown("<p style='font-size:0.92rem; font-weight:800; color:#0F172A; margin-bottom:8px;'>📋 Direktori Anggota Terverifikasi</p>", unsafe_allow_html=True)
        users_list = db_manager.get_all_users()
        
        if not users_list:
            st.markdown("""
            <div style="text-align: center; padding: 48px 16px; background: #F8FAFC; border: 1.5px dashed #CBD5E1; border-radius: 14px; color: #64748B;">
                <div style="font-size: 2.2rem; margin-bottom: 8px;">👥</div>
                <div style="font-weight: 700; font-size: 0.95rem; color: #0F172A; margin-bottom: 4px;">Belum Ada Anggota Terdaftar</div>
                <div style="font-size: 0.82rem; color: #64748B; max-width: 320px; margin: 0 auto;">
                    Gunakan formulir pendaftaran di sebelah kiri untuk menambahkan personil pertama ke dalam sistem.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            search_query = st.text_input("Cari personil:", placeholder="Cari nama atau NIM...", label_visibility="collapsed")
            if search_query:
                users_list = [u for u in users_list if search_query.lower() in u["name"].lower() or search_query.lower() in u["identifier"].lower()]
                
            st.caption(f"Menampilkan {len(users_list)} anggota terdaftar dalam sistem")
            
            st_box = st.container(height=460)
            with st_box:
                for u in users_list:
                    u_emb = u.get("embedding")
                    is_multi = isinstance(u_emb, list) and len(u_emb) > 0 and isinstance(u_emb[0], list)
                    n_templates = len(u_emb) if is_multi else (1 if u_emb else 0)
                    
                    badge_mode = (
                        f"<span style='background:#DCFCE7; color:#166534; font-size:0.68rem; font-weight:700; padding:2px 8px; border-radius:9999px;'>🟢 {n_templates} Templates (Multi-Angle)</span>"
                        if is_multi else
                        "<span style='background:#FEF3C7; color:#92400E; font-size:0.68rem; font-weight:700; padding:2px 8px; border-radius:9999px;'>⚠️ 1 Template (Single)</span>"
                    )
                    
                    u_c1, u_c2, u_c3 = st.columns([1.8, 6.4, 1.8])
                    with u_c1:
                        p_file = Path(u["photo_path"])
                        if p_file.exists():
                            st.image(str(p_file), width=52)
                        else:
                            st.markdown("""
                            <div style="width: 48px; height: 48px; border-radius: 10px; background: #E2E8F0; display: flex; align-items: center; justify-content: center; font-size: 1.2rem;">
                                👤
                            </div>
                            """, unsafe_allow_html=True)
                    with u_c2:
                        st.markdown(
                            f"<div style='font-weight:700; font-size:0.90rem; color:#0F172A;'>{u['name']}</div>"
                            f"<div style='font-size:0.75rem; color:#475569; font-weight:500; margin-bottom:3px;'>NIM: <code style='color:#0F172A; background:#E2E8F0; padding:1px 5px; border-radius:4px;'>{u['identifier']}</code> • {u['role']}</div>"
                            f"<div>{badge_mode}</div>",
                            unsafe_allow_html=True
                        )
                    with u_c3:
                        if st.button("🗑️", key=f"del_{u['id']}", help=f"Hapus {u['name']}"):
                            db_manager.delete_user(u["id"])
                            st.toast(f"Anggota {u['name']} berhasil dihapus.")
                            st.rerun()
                    
                    with st.expander(f"➕ Tambah / Perbarui Foto ({u['name']})", expanded=False):
                        st.caption("Unggah foto wajah sudut/kondisi lain untuk memperkaya galeri biometrik.")
                        u_p = st.file_uploader(f"Pilih file foto tambahan ({u['name']}):", type=["jpg", "png", "jpeg"], key=f"add_file_{u['id']}")
                        
                        if st.button(f"💾 Simpan Template Tambahan", key=f"btn_add_emb_{u['id']}", type="primary"):
                            if not u_p:
                                st.warning("Silakan pilih berkas foto terlebih dahulu.")
                            else:
                                with st.spinner("Mengekstrak fitur biometrik tambahan..."):
                                    suc, new_e, new_crop, m = face_engine.register_face_from_image(u_p.getvalue())
                                    if suc and new_e is not None:
                                        db_manager.append_user_embedding(u["id"], new_e)
                                        st.success(f"🎉 Sukses! {u['name']} sekarang memiliki template biometrik lengkap.")
                                        time.sleep(1)
                                        st.rerun()
                                    else:
                                        st.error(f"Gagal ekstrak: {m}")
                                        
                    st.markdown("<hr style='margin: 8px 0; border: none; border-top: 1px solid #F1F5F9;'>", unsafe_allow_html=True)
                    
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# VIEW 3: RIWAYAT PRESENSI & LAPORAN
# ------------------------------------------------------------------------------
elif "Riwayat Presensi" in nav_selection:
    st.markdown("""
    <div class="main-workspace">
        <div class="workspace-header">
            <div>
                <h1 class="ws-title">Audit Trail & Riwayat Kehadiran</h1>
                <div class="ws-sub">Rekapitulasi lengkap riwayat presensi masuk, status kepatuhan protokol, dan bukti verifikasi AI.</div>
            </div>
            <div>
                <span class="status-badge">📊 Database SQLite Connected</span>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    # Filter Toolbar Rapi
    f_c1, f_c2, f_c3 = st.columns([4, 4, 2.8], gap="medium")
    with f_c1:
        f_date = st.date_input("Filter Berdasarkan Tanggal:", value=None)
    with f_c2:
        f_comp = st.selectbox("Status Kepatuhan:", ["Semua", "PATUH", "MELANGGAR"])
    with f_c3:
        st.markdown("<label style='font-size: 0.84rem; font-weight: 700; color: #0F172A; display: block; margin-bottom: 6px;'>Tindakan Filter:</label>", unsafe_allow_html=True)
        reset_filter = st.button("🔄 Reset Filter", type="secondary", width="stretch")
        if reset_filter:
            f_date = None
            f_comp = "Semua"
            st.rerun()
            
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
        tot_patuh_shown = len(df_raw[df_raw["compliance"] == "PATUH"])
        tot_melanggar_shown = len(df_raw[df_raw["compliance"] == "MELANGGAR"])
        
        st.markdown(f"""
        <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 18px; margin-top: 14px;">
            <div class="stat-card">
                <div style="font-size: 0.70rem; font-weight: 800; color: #64748B; text-transform: uppercase;">LOG DITAMPILKAN</div>
                <div class="stat-val">{tot_shown}</div>
                <div style="font-size: 0.75rem; color: #94A3B8; font-weight: 500;">Entri Data Terverifikasi</div>
            </div>
            <div class="stat-card stat-card-accent-emerald">
                <div style="font-size: 0.70rem; font-weight: 800; color: #15803D; text-transform: uppercase;">TOTAL PATUH</div>
                <div class="stat-val" style="color: #15803D;">{tot_patuh_shown}</div>
                <div style="font-size: 0.75rem; color: #166534; font-weight: 500;">Masker Sesuai Protokol</div>
            </div>
            <div class="stat-card stat-card-accent-red">
                <div style="font-size: 0.70rem; font-weight: 800; color: #DC2626; text-transform: uppercase;">PELANGGARAN</div>
                <div class="stat-val" style="color: #DC2626;">{tot_melanggar_shown}</div>
                <div style="font-size: 0.75rem; color: #991B1B; font-weight: 500;">Tanpa / Salah Masker</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        df_display = df_raw[["id", "timestamp", "name", "identifier", "mask_status", "compliance", "confidence"]].copy()
        
        label_map = {
            "masked_face": "Masker Benar (Hidung & Mulut)",
            "unmasked_face": "Wajah Tanpa Masker",
            "incorrectly_masked_face": "Masker Melorot / Salah Pasang"
        }
        df_display["mask_status"] = df_display["mask_status"].map(lambda x: label_map.get(x, x))
        df_display["confidence"] = df_display["confidence"].apply(lambda v: f"{v*100:.1f}%")
        
        df_display.columns = ["ID Log", "Waktu Presensi", "Nama Personil", "NIM / ID", "Kategori Masker", "Status Kepatuhan", "Keyakinan AI"]
        
        st.dataframe(df_display, width="stretch", hide_index=True)
        
        csv_export = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Unduh Laporan Resmi (CSV / Excel)",
            data=csv_export,
            file_name=f"laporan_presensi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            type="primary"
        )
        
    st.markdown("</div>", unsafe_allow_html=True)

"""Dashboard Analisis Sentimen Instagram, TikTok, dan X."""
import os
import re
from contextlib import contextmanager
from datetime import date

import bcrypt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import psycopg2
import streamlit as st

st.set_page_config(
    page_title="Dashboard Analisis Sentimen",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet warna modern
HD = "#1D3F6E"
HD_DARK = "#0B2545"
HD_LIGHT = "#E9EEF5"
ACCENT = "#5B6B7F"
POS = "#2F5D8C"
NEG = "#A8875A"
MUTED = "#64748B"
BG = "#F4F6F9"
CARD_BG = "#FFFFFF"
BORDER = "#E2E8F0"
IG_COLOR = "#1D3F6E"
TT_COLOR = "#5B7DA3"
X_COLOR = "#9AA8B8"

WAKTU_LATIH = {
    ("Instagram", "Naive Bayes"): 0.4, ("Instagram", "SVM"): 57.5,
    ("Instagram", "Naive Bayes (Complement)"): 0.4, ("Instagram", "SVM (kernel linear)"): 57.5,
    ("TikTok", "Naive Bayes"): 0.3, ("TikTok", "SVM"): 64.9,
    ("TikTok", "Naive Bayes (Complement)"): 0.3, ("TikTok", "SVM (kernel linear)"): 64.9,
    ("X", "Naive Bayes"): 0.3, ("X", "SVM"): 50.4,
    ("X", "Naive Bayes (Complement)"): 0.3, ("X", "SVM (kernel linear)"): 50.4,
}


def warna_aplikasi(nama: str) -> str:
    n = nama.lower()
    if "insta" in n: return IG_COLOR
    if "tik" in n: return TT_COLOR
    return X_COLOR


# CSS modern — pakai st.html supaya tidak kena sanitize markdown
try:
    _css_render = st.html
except AttributeError:
    def _css_render(txt):
        st.markdown(txt, unsafe_allow_html=True)

_css_render("""
    <meta name="color-scheme" content="light only">
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Paksa tema terang di semua perangkat (termasuk mobile browser dark mode) */
    :root {color-scheme: light only !important;}
    html {color-scheme: light only !important; background: #F4F6F9 !important;}
    body {background: #F4F6F9 !important; color: #0F172A !important;}

    html, body, [data-testid="stAppViewContainer"] * {
        font-family: 'Inter', -apple-system, sans-serif !important;
    }
    header, footer, #MainMenu {visibility: hidden;}
    .stApp {background: #F4F6F9 !important;}
    [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"] {
        background: #F4F6F9 !important; color: #0F172A !important;
    }
    .main, .block-container {background: transparent !important; color: #0F172A !important;}

    /* Override dark-mode preferensi browser/OS — semua teks tetap gelap di latar terang */
    @media (prefers-color-scheme: dark) {
        :root, html, body, .stApp,
        [data-testid="stAppViewContainer"], [data-testid="stMain"],
        [data-testid="stHeader"], .main, .block-container {
            background: #F4F6F9 !important;
            color: #0F172A !important;
            color-scheme: light only !important;
        }
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {
            background: #FFFFFF !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] * {color: #0F172A !important;}
        [data-testid="stSidebar"] .sidebar-brand {color: #0B2545 !important;}
        /* Input, textarea, select agar tetap latar terang */
        input, textarea, select {
            background: #FFFFFF !important;
            color: #0F172A !important;
            -webkit-text-fill-color: #0F172A !important;
        }
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stDateInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"] {
            background: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #E2E8F0 !important;
        }
        /* Kartu dan container tetap putih */
        [data-testid="stMetric"], [data-testid="stExpander"],
        div[data-testid="stTable"], div[data-testid="stDataFrame"] {
            background: #FFFFFF !important; color: #0F172A !important;
        }
        /* Markdown dan paragraf tetap teks gelap */
        [data-testid="stMarkdown"], [data-testid="stMarkdown"] * {color: #0F172A !important;}
        h1, h2, h3, h4, h5, h6, p, span, label, div {color: inherit !important;}
    }
    .block-container {padding-top: 1.2rem !important; padding-bottom: 2.5rem; max-width: 1400px !important;}

    /* Sidebar modern */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] > div {padding-top: 1.2rem;}
    .sidebar-brand {
        display: flex; align-items: center; gap: 0.5rem;
        color: #1D3F6E; font-weight: 700; font-size: 1.05rem;
        padding: 0.4rem 0.6rem 1rem 0.6rem;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 0.8rem;
    }
    .sidebar-brand-icon {
        width: 32px; height: 32px; border-radius: 8px;
        background: linear-gradient(135deg, #1D3F6E 0%, #0B2545 100%);
        display: flex; align-items: center; justify-content: center;
        color: white; font-size: 1.1rem;
    }

    /* Sidebar nav vertical pill */
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
        display: flex; flex-direction: column; gap: 4px; padding: 0;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label {
        background: transparent !important; border: none !important;
        padding: 0.8rem 1rem !important; border-radius: 10px !important;
        margin: 0 !important; cursor: pointer;
        font-weight: 600; font-size: 1rem;
        color: #1E293B !important;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label p {
        font-size: 1rem !important; font-weight: 600 !important;
        color: inherit !important; margin: 0 !important;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:hover {
        background: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(135deg, #1D3F6E 0%, #0B2545 100%) !important;
        color: white !important;
        box-shadow: 0 2px 8px rgba(29,63,110,0.25);
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) p {
        color: white !important;
    }
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label > div:first-child {display: none !important;}

    /* Sidebar collapse button DI DALAM sidebar (tombol tutup) — ganti ikon chevron kiri */
    [data-testid="stSidebarCollapseButton"] button,
    [data-testid="stSidebar"] [data-testid="baseButton-headerNoPadding"] {
        font-size: 0 !important;
        line-height: 0 !important;
        color: transparent !important;
        text-indent: -9999px !important;
        width: 32px !important;
        height: 32px !important;
        min-width: 32px !important;
        padding: 0 !important;
        overflow: hidden !important;
        background-color: #F1F5F9 !important;
        background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%231E5A8A' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'><polyline points='15 18 9 12 15 6'/></svg>") !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 18px 18px !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebarCollapseButton"] button * {
        display: none !important;
        visibility: hidden !important;
    }

    /* Tombol hamburger buka sidebar — super visible, pojok kiri atas */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"] {
        display: block !important;
        opacity: 1 !important;
        visibility: visible !important;
        position: fixed !important;
        top: 0.8rem !important;
        left: 0.8rem !important;
        z-index: 999999 !important;
        background: transparent !important;
    }
    [data-testid="collapsedControl"] button,
    [data-testid="stSidebarCollapsedControl"] button {
        width: 44px !important;
        height: 44px !important;
        min-width: 44px !important;
        padding: 0 !important;
        background-color: #1D3F6E !important;
        background-image: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='26' height='26' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'><line x1='3' y1='6' x2='21' y2='6'/><line x1='3' y1='12' x2='21' y2='12'/><line x1='3' y1='18' x2='21' y2='18'/></svg>') !important;
        background-repeat: no-repeat !important;
        background-position: center !important;
        background-size: 24px 24px !important;
        border: 2px solid white !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 16px rgba(0,0,0,0.25) !important;
        font-size: 0 !important;
        color: transparent !important;
        cursor: pointer;
    }
    [data-testid="collapsedControl"] button:hover,
    [data-testid="stSidebarCollapsedControl"] button:hover {
        background-color: #0B2545 !important;
        transform: scale(1.05);
    }
    [data-testid="collapsedControl"] button *,
    [data-testid="stSidebarCollapsedControl"] button * {
        display: none !important;
    }

    /* (Bottom nav mobile dihapus — pakai sidebar untuk semua ukuran layar) */

    /* Mobile responsive — sidebar teks jelas, background lebih kontras */
    @media (max-width: 768px) {
        [data-testid="stSidebar"] {
            background: #FFFFFF !important;
            box-shadow: 4px 0 20px rgba(0,0,0,0.1) !important;
            width: 85vw !important;
            min-width: 280px !important;
            max-width: 340px !important;
        }
        [data-testid="stSidebar"] > div {padding-top: 2rem !important;}
        [data-testid="stSidebar"] .sidebar-brand {
            color: #0B2545 !important;
            font-size: 1.15rem !important;
        }
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label {
            padding: 1rem 1.2rem !important;
            font-size: 1.05rem !important;
            color: #0F172A !important;
            background: #F1F5F9 !important;
            border: 2px solid #CBD5E1 !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        }
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label p,
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label span {
            color: #0F172A !important;
            font-weight: 700 !important;
            opacity: 1 !important;
        }
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(135deg, #1D3F6E 0%, #0B2545 100%) !important;
            border-color: #0B2545 !important;
            box-shadow: 0 4px 12px rgba(29,63,110,0.4) !important;
        }
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) p,
        [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) span {
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }
        /* Info user di bawah sidebar */
        [data-testid="stSidebar"] [data-testid="stMarkdown"] div {
            color: #0B2545 !important;
        }
    }

    /* Main radio pill */
    .main .stRadio > div[role="radiogroup"] {gap: 6px; flex-wrap: wrap; margin-bottom: 0.3rem;}
    .main .stRadio > div[role="radiogroup"] > label {
        background: #FFFFFF !important; border: 1px solid #E2E8F0 !important;
        padding: 0.45rem 1.2rem !important; border-radius: 24px !important;
        margin: 0 !important; cursor: pointer; font-weight: 500;
        color: #64748B !important; font-size: 0.88rem;
    }
    .main .stRadio > div[role="radiogroup"] > label:hover {
        background: #F1F5F9 !important; border-color: #CBD5E1 !important;
    }
    .main .stRadio > div[role="radiogroup"] > label:has(input:checked) {
        background: #1D3F6E !important; color: white !important; border-color: #1D3F6E !important;
    }
    .main .stRadio > div[role="radiogroup"] > label > div:first-child {display: none !important;}
    .main .stRadio > div[role="radiogroup"] > label > div:last-child p {color: inherit !important; margin: 0;}

    /* Judul halaman */
    .page-title {
        color: #0B2545; font-size: 1.75rem; font-weight: 700;
        margin: 0 0 0.3rem 0; letter-spacing: -0.02em;
    }
    .page-subtitle {
        color: #64748B; font-size: 0.95rem; margin-bottom: 1.2rem;
    }

    /* Kartu metrik kecil */
    .metrik-kecil {
        background: #FFFFFF; padding: 1rem 1.1rem;
        border-radius: 12px; border: 1px solid #E2E8F0;
        transition: all 0.2s ease;
        position: relative; overflow: hidden;
    }
    .metrik-kecil::before {
        content: ''; position: absolute; top: 0; left: 0;
        width: 100%; height: 3px;
        background: linear-gradient(90deg, #1D3F6E, #2F5D8C);
    }
    .metrik-kecil:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
        transform: translateY(-1px);
    }
    .metrik-kecil-label {
        color: #64748B; font-size: 0.73rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.4px;
    }
    .metrik-kecil-nilai {
        font-size: 1.5rem; font-weight: 700; color: #0B2545;
        margin-top: 0.3rem; line-height: 1.1;
    }
    .metrik-kecil-sub {color: #94A3B8; font-size: 0.78rem; margin-top: 0.2rem;}

    /* Kartu per aplikasi */
    .kartu-app {
        background: #FFFFFF; padding: 1.3rem;
        border-radius: 12px; border: 1px solid #E2E8F0;
        transition: all 0.2s ease; min-height: 240px;
        position: relative; overflow: hidden;
    }
    .kartu-app::before {
        content: ''; position: absolute; top: 0; left: 0;
        width: 4px; height: 100%;
    }
    .kartu-app.ig::before {background: #5B6B7F;}
    .kartu-app.tt::before {background: #5B7DA3;}
    .kartu-app.x::before {background: #9AA8B8;}
    .kartu-app:hover {box-shadow: 0 6px 20px rgba(0,0,0,0.06); transform: translateY(-2px);}
    .kartu-app-nama {font-size: 1.4rem; font-weight: 700; margin: 0;}
    .kartu-app-pct {font-size: 2.6rem; font-weight: 800; margin: 0.9rem 0 0.1rem 0; line-height: 1; letter-spacing: -0.02em;}
    .kartu-app-pos {color: #64748B; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.8rem;}
    .mini-bar {display: flex; width: 100%; height: 10px; border-radius: 5px; overflow: hidden; margin-bottom: 0.7rem; background: #F1F5F9;}
    .kartu-app-stat {color: #64748B; font-size: 0.8rem; line-height: 1.5;}

    /* Kartu umum */
    .kartu {
        background: #FFFFFF; padding: 1.3rem;
        border-radius: 12px; border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .kartu-judul {
        color: #0B2545; font-weight: 700; font-size: 1.05rem;
        margin-bottom: 1rem; letter-spacing: -0.01em;
    }
    /* st.container(border=True) distyling seperti .kartu */
    .main [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border-radius: 12px !important;
        border: 1px solid #E2E8F0 !important;
        padding: 1rem 1.3rem !important;
        margin-bottom: 1rem;
    }

    /* Insight bullets */
    .insight {display: flex; gap: 0.7rem; padding: 0.4rem 0; align-items: flex-start;}
    .insight-dot {
        width: 8px; height: 8px; border-radius: 50%;
        background: linear-gradient(135deg, #1D3F6E, #2F5D8C);
        margin-top: 0.5rem; flex-shrink: 0;
    }
    .insight-text {font-size: 0.93rem; color: #334155; line-height: 1.6;}

    /* Banner insight kuning */
    .banner-insight {
        background: linear-gradient(135deg, #F3F5F8 0%, #E9EEF5 100%);
        border: 1px solid #CFDAE6;
        color: #13315C; padding: 1rem 1.2rem;
        border-radius: 10px; margin: 1rem 0;
        font-size: 0.93rem;
    }
    .banner-insight b {color: #0B2545;}

    /* Info box biru */
    .info-biru {
        background: #EEF2F7; border: 1px solid #CFDAE6;
        color: #1D3F6E; padding: 0.9rem 1.1rem;
        border-radius: 10px; margin: 1rem 0; font-size: 0.92rem;
    }

    /* Login modern — ringkas, tanpa perlu scroll */
    .login-header {
        text-align: center; padding: 0.4rem 0 1rem 0;
    }
    .login-logo {
        width: 54px; height: 54px; border-radius: 14px;
        background: linear-gradient(135deg, #1D3F6E 0%, #0B2545 100%);
        display: inline-flex; align-items: center; justify-content: center;
        color: white; font-size: 1.6rem;
        box-shadow: 0 8px 20px rgba(29,63,110,0.25);
        margin-bottom: 0.7rem;
    }
    .login-title {
        color: #0B2545; text-align: center; font-size: 1.55rem;
        font-weight: 800; margin: 0 0 0.3rem 0; letter-spacing: -0.02em;
    }
    .login-subtitle {
        color: #64748B; text-align: center; font-size: 0.88rem;
        margin: 0;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px; font-weight: 600; font-size: 0.9rem;
        transition: all 0.15s ease;
    }
    .stButton > button[kind="primary"],
    .stForm button[kind="primaryFormSubmit"],
    .stForm button[kind="primary"],
    [data-testid="stFormSubmitButton"] button,
    .stFormSubmitButton button,
    button[data-testid="baseButton-primaryFormSubmit"],
    button[data-testid*="primaryForm"],
    form button[type="submit"] {
        background: linear-gradient(135deg, #1D3F6E 0%, #0B2545 100%) !important;
        background-color: #1D3F6E !important;
        border: none !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 8px rgba(29,63,110,0.2);
    }
    .stButton > button[kind="primary"]:hover,
    .stForm button[kind="primaryFormSubmit"]:hover,
    .stForm button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] button:hover,
    .stFormSubmitButton button:hover,
    button[data-testid="baseButton-primaryFormSubmit"]:hover,
    form button[type="submit"]:hover {
        background: linear-gradient(135deg, #0B2545 0%, #081B33 100%) !important;
        background-color: #0B2545 !important;
        box-shadow: 0 4px 14px rgba(29,63,110,0.3);
        transform: translateY(-1px);
        color: #FFFFFF !important;
    }

    /* Password visibility toggle button → sembunyikan total (biar tidak ada "visibili") */
    [data-testid="stPasswordVisibilityToggleButton"],
    button[aria-label*="password" i],
    button[aria-label*="visibility" i],
    .stTextInput div[data-baseweb="input"] button {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
        visibility: hidden !important;
        overflow: hidden !important;
    }

    /* File uploader — kecilkan ukuran teks dan tombol supaya tidak melebihi kotak */
    [data-testid="stFileUploaderDropzone"] {
        padding: 0.8rem !important;
        min-height: auto !important;
    }
    [data-testid="stFileUploaderDropzone"] button,
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] div {
        font-size: 0.85rem !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        padding: 0.45rem 1rem !important;
        font-size: 0.82rem !important;
        white-space: nowrap !important;
    }
    [data-testid="stFileUploaderDropzone"] section {
        padding: 0.6rem !important;
    }
    [data-testid="stFileUploaderFileName"] {
        font-size: 0.82rem !important;
    }

    /* Input & selectbox modern */
    .stTextInput input, .stSelectbox > div > div, .stDateInput input {
        border-radius: 8px !important;
        border: 1px solid #E2E8F0 !important;
        font-size: 0.9rem;
    }
    .stTextInput input:focus {
        border-color: #1D3F6E !important;
        box-shadow: 0 0 0 3px rgba(29,63,110,0.1) !important;
    }

    /* Tabel st.table */
    .stTable thead tr th {
        background: #F1F5F9; color: #0B2545;
        font-weight: 700; font-size: 0.82rem;
        text-transform: uppercase; letter-spacing: 0.3px;
    }
    .stTable tbody tr td {font-size: 0.88rem; color: #334155;}

    /* Tabel Riwayat Unggahan — scroll menyamping di mobile.
       Semua sel satu baris (nowrap) + ellipsis supaya tidak pecah vertikal. */
    .riwayat-scroll {
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        width: 100%;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        background: #FFFFFF;
    }
    .riwayat-tbl {
        width: 100%;
        min-width: 1100px;       /* lebih lebar supaya catatan tidak terlalu sempit */
        border-collapse: collapse;
        font-size: 0.88rem;
        color: #334155;
        table-layout: fixed;     /* lebar kolom ditentukan dari <col>/width, bukan isi */
    }
    /* Lebar tiap kolom supaya konsisten */
    .riwayat-tbl th:nth-child(1), .riwayat-tbl td:nth-child(1) {width: 52px;}   /* ID      */
    .riwayat-tbl th:nth-child(2), .riwayat-tbl td:nth-child(2) {width: 150px;}  /* Waktu   */
    .riwayat-tbl th:nth-child(3), .riwayat-tbl td:nth-child(3) {width: 110px;}  /* Pengguna*/
    .riwayat-tbl th:nth-child(4), .riwayat-tbl td:nth-child(4) {width: 110px;}  /* Aplikasi*/
    .riwayat-tbl th:nth-child(5), .riwayat-tbl td:nth-child(5) {width: 230px;}  /* Berkas  */
    .riwayat-tbl th:nth-child(6), .riwayat-tbl td:nth-child(6) {width: 70px;}   /* Baris   */
    .riwayat-tbl th:nth-child(7), .riwayat-tbl td:nth-child(7) {width: 110px;}  /* Status  */
    .riwayat-tbl th:nth-child(8), .riwayat-tbl td:nth-child(8) {width: auto;}   /* Catatan */
    .riwayat-tbl thead th {
        background: #F1F5F9;
        color: #0B2545;
        font-weight: 700;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.3px;
        text-align: left;
        padding: 0.65rem 0.8rem;
        border-bottom: 1px solid #E2E8F0;
        white-space: nowrap;
    }
    .riwayat-tbl thead th.r-num {text-align: right;}
    /* SEMUA sel: satu baris + ellipsis kalau terlalu panjang */
    .riwayat-tbl tbody td {
        padding: 0.55rem 0.8rem;
        border-bottom: 1px solid #F1F5F9;
        vertical-align: middle;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .riwayat-tbl tbody td.r-berkas,
    .riwayat-tbl tbody td.r-catatan {
        font-size: 0.82rem;
        color: #475569;
    }
    .riwayat-tbl tbody td.r-num {text-align: right;}
    .riwayat-tbl tbody tr:nth-child(even) {background: #FAFBFC;}
    .riwayat-tbl tbody tr:hover {background: #F4F6F9;}

    /* Mobile: ukuran lebih kecil tapi tetap nowrap */
    @media (max-width: 768px) {
        .riwayat-scroll {
            position: relative;
            box-shadow: inset -12px 0 10px -10px rgba(0,0,0,0.15);
        }
        .riwayat-tbl {font-size: 0.82rem; min-width: 900px;}
        .riwayat-tbl thead th {padding: 0.5rem 0.6rem; font-size: 0.68rem;}
        .riwayat-tbl tbody td {padding: 0.5rem 0.6rem;}
        /* Kolom lebih sempit di mobile */
        .riwayat-tbl th:nth-child(5), .riwayat-tbl td:nth-child(5) {width: 180px;}
    }

    /* Streamlit tabs (login) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem; border-bottom: 1px solid #E2E8F0;
        padding: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent; border: none;
        padding: 0.6rem 0; color: #64748B;
        font-weight: 600; font-size: 0.95rem;
    }
    .stTabs [aria-selected="true"] {
        color: #1D3F6E !important;
        border-bottom: 2px solid #1D3F6E !important;
    }

    /* Hilangkan default label jarak */
    .stSelectbox label, .stDateInput label, .stTextInput label,
    .stRadio > label, .stFileUploader label {
        font-weight: 500; color: #475569; font-size: 0.85rem;
    }
    </style>
""")

_css_render("""
<style>
/* ===== Tema korporat (override) ===== */
.stApp {background:#F4F6F9 !important;}
.block-container {padding-top:2.6rem !important;}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child,
[data-testid="stSidebar"] [role="radiogroup"] label [data-testid="stRadioIcon"],
[data-testid="stSidebar"] [role="radiogroup"] input[type="radio"],
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {display:none !important;}
/* Sidebar navy */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {
    background:linear-gradient(180deg,#0B2545 0%,#13315C 100%) !important;
    border-right:none !important;
}
[data-testid="stSidebar"] * {color:#E6ECF3 !important;}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label {
    background:transparent !important; border:none !important; border-radius:6px !important;
    border-left:3px solid transparent !important; padding:0.55rem 0.8rem !important; margin:1px 0 !important;
}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label p {color:#C9D4E2 !important; font-weight:500 !important;}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:hover {background:rgba(255,255,255,0.06) !important;}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) {
    background:rgba(255,255,255,0.10) !important; border-left:3px solid #8FA3BA !important; box-shadow:none !important;
}
[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) p {color:#FFFFFF !important; font-weight:700 !important;}
[data-testid="stSidebar"] .stButton button {
    background:transparent !important; border:1px solid rgba(255,255,255,0.35) !important; color:#FFFFFF !important;
}
[data-testid="stSidebar"] .stButton button:hover {background:rgba(255,255,255,0.10) !important;}
[data-testid="stSidebar"] .stButton button p {color:#FFFFFF !important;}
@media (prefers-color-scheme: dark) {
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {background:linear-gradient(180deg,#0B2545 0%,#13315C 100%) !important;}
    [data-testid="stSidebar"] * {color:#E6ECF3 !important;}
}
@media (max-width: 768px) {
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {background:linear-gradient(180deg,#0B2545 0%,#13315C 100%) !important;}
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label p,
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label span {color:#E6ECF3 !important;}
    [data-testid="stSidebar"] .stRadio > div[role="radiogroup"] > label:has(input:checked) {background:rgba(255,255,255,0.12) !important;}
    .hdr-meta {display:none !important;}
    .login-brand {min-height:auto !important; padding:1.3rem 1.2rem !important;}
    .login-brand .lb-list {display:none !important;}
}
[data-testid="stSidebar"] .stRadio, [data-testid="stSidebar"] .stRadio > div, [data-testid="stSidebar"] [data-testid="stRadio"] > div {width:100% !important;}
button:disabled, button[disabled] {opacity:0.45 !important; cursor:not-allowed !important;}
[data-testid="stSidebar"] [role="radiogroup"] {width:100% !important; display:flex !important; flex-direction:column !important;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {
    display:flex !important; width:100% !important; box-sizing:border-box !important; border-radius:6px !important; border-left:3px solid transparent !important;
    padding:0.55rem 0.8rem !important; margin:1px 0 !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {color:#C9D4E2 !important; font-weight:500 !important;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background:rgba(255,255,255,0.06) !important;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) {
    background:rgba(255,255,255,0.10) !important; border-left:3px solid #8FA3BA !important;
}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p,
[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p {color:#FFFFFF !important; font-weight:700 !important;}
.banner-insight {padding:0.75rem 1rem !important; margin:0.2rem 0 0.9rem 0 !important;}
/* Kartu konten: sudut tegas, bayangan halus */
[data-testid="stVerticalBlockBorderWrapper"] {
    background:#FFFFFF !important; border-radius:8px !important; border:1px solid #DCE3EB !important;
    box-shadow:0 1px 2px rgba(11,37,69,0.06) !important;
}
/* Tombol utama */
.stButton button[kind="primary"], .stFormSubmitButton button, [data-testid="baseButton-primary"],
[data-testid="stBaseButton-primary"] {
    background:#1D3F6E !important; border:1px solid #1D3F6E !important; border-radius:6px !important; color:#FFFFFF !important;
}
.stButton button[kind="primary"]:hover, .stFormSubmitButton button:hover {background:#0B2545 !important;}
/* Tab */
.stTabs [data-baseweb="tab-list"] {border-bottom:2px solid #DCE3EB !important; gap:4px;}
.stTabs [aria-selected="true"] {color:#1D3F6E !important; font-weight:700 !important;}
.stTabs [data-baseweb="tab-highlight"] {background:#1D3F6E !important;}
/* Banner insight korporat */
.banner-insight {background:#FFFFFF !important; border:1px solid #DCE3EB !important; border-left:4px solid #1D3F6E !important;
    border-radius:6px !important; color:#1F2D3D !important;}
</style>
""")

_css_render("""
<style>
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"] {display:none !important;}
[data-testid="stHeader"] {background:transparent !important;}
.block-container {max-width:1320px !important; padding-left:2.2rem !important; padding-right:2.2rem !important; padding-bottom:1.5rem !important;}
[data-testid="stVerticalBlockBorderWrapper"] {padding:1.15rem 1.3rem 1.25rem 1.3rem !important;}
.insight {display:flex !important; gap:0.7rem; padding:0.4rem 0 !important; border-bottom:1px solid #EEF2F7; align-items:center !important;}
.insight-dot {width:6px !important; height:6px !important; border-radius:1px !important; background:#1D3F6E !important; margin-top:0 !important;}
.insight-text {color:#1F2D3D !important;}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
[data-testid="stSidebar"] [data-testid="stRadio"], [data-testid="stSidebar"] [data-testid="stRadioGroup"],
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div, [data-testid="stSidebar"] [data-testid="stRadioOption"] {width:100% !important; max-width:none !important;}
[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div {flex-direction:column !important;}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .insight) {padding-bottom:0.7rem !important;}
[data-testid="stDataFrame"] {border:1px solid #DCE3EB; border-radius:6px;}
.app-footer {margin-top:2rem; padding:0.9rem 0 0.2rem 0; border-top:1px solid #DCE3EB; display:flex;
    justify-content:space-between; flex-wrap:wrap; gap:0.5rem; font-size:0.75rem; color:#6B7A8C;}
@media (max-width:768px){ .block-container{padding-left:1rem !important; padding-right:1rem !important;} }
</style>
""")




# ---------------------------------------------------------------------------
# Koneksi basis data
# ---------------------------------------------------------------------------
def _get_dsn() -> str:
    try: return st.secrets["DATABASE_URL"]
    except Exception: return os.environ["DATABASE_URL"]


def _buat_koneksi():
    return psycopg2.connect(_get_dsn(), sslmode="require")


def get_conn():
    conn = st.session_state.get("_db_conn")
    if conn is None or getattr(conn, "closed", 1):
        conn = _buat_koneksi()
        st.session_state["_db_conn"] = conn
    else:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1"); cur.fetchone()
        except Exception:
            try: conn.close()
            except Exception: pass
            conn = _buat_koneksi()
            st.session_state["_db_conn"] = conn
    return conn


def kueri(sql: str, params: tuple = ()) -> pd.DataFrame:
    for percobaan in range(2):
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                cols = [d[0] for d in cur.description]
                data = cur.fetchall()
            return pd.DataFrame(data, columns=cols)
        except (psycopg2.InterfaceError, psycopg2.OperationalError):
            try: conn.close()
            except Exception: pass
            st.session_state.pop("_db_conn", None)
            if percobaan == 1: raise
        except Exception:
            try: conn.rollback()
            except Exception: pass
            raise
    return pd.DataFrame()


def eksekusi(sql: str, params: tuple = ()) -> None:
    for percobaan in range(2):
        conn = get_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(sql, params)
            conn.commit()
            return
        except (psycopg2.InterfaceError, psycopg2.OperationalError):
            try: conn.close()
            except Exception: pass
            st.session_state.pop("_db_conn", None)
            if percobaan == 1: raise
        except Exception:
            try: conn.rollback()
            except Exception: pass
            raise


# ---------------------------------------------------------------------------
# Autentikasi
# ---------------------------------------------------------------------------
def masuk(username: str, password: str):
    df = kueri(
        "SELECT id_user, username, password_hash, role FROM users WHERE username = %s",
        (username.strip(),),
    )
    if df.empty: return None
    row = df.iloc[0]
    try:
        cocok = bcrypt.checkpw(password.encode("utf-8"), row["password_hash"].encode("utf-8"))
    except Exception:
        cocok = False
    if not cocok: return None
    return {"id_user": int(row["id_user"]), "username": row["username"], "role": row["role"]}


def daftar(username: str, password: str, konfirmasi: str):
    username = username.strip()
    if len(username) < 3: return False, "Username minimal 3 karakter."
    if len(password) < 6: return False, "Password minimal 6 karakter."
    if password != konfirmasi: return False, "Konfirmasi password tidak cocok."
    ada = kueri("SELECT 1 FROM users WHERE username = %s", (username,))
    if not ada.empty: return False, "Username sudah terpakai."
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    eksekusi(
        "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, 'Pengguna')",
        (username, hashed),
    )
    return True, "Akun berhasil dibuat. Silakan masuk."


def tambah_akun(username: str, password: str, role: str):
    username = username.strip()
    if len(username) < 3: return False, "Username minimal 3 karakter."
    if len(password) < 6: return False, "Password minimal 6 karakter."
    if role not in ("Admin", "Pengguna"): return False, "Peran tidak valid."
    ada = kueri("SELECT 1 FROM users WHERE username = %s", (username,))
    if not ada.empty: return False, "Username sudah terpakai."
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    eksekusi(
        "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s)",
        (username, hashed, role),
    )
    return True, f"Akun {username} berhasil dibuat sebagai {role}."


def ubah_akun(id_user: int, password_baru: str = "", role_baru: str = ""):
    if password_baru:
        if len(password_baru) < 6: return False, "Password minimal 6 karakter."
        hashed = bcrypt.hashpw(password_baru.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        eksekusi("UPDATE users SET password_hash = %s WHERE id_user = %s", (hashed, id_user))
    if role_baru:
        if role_baru not in ("Admin", "Pengguna"): return False, "Peran tidak valid."
        eksekusi("UPDATE users SET role = %s WHERE id_user = %s", (role_baru, id_user))
    return True, "Akun berhasil diubah."


def hapus_akun(id_user: int):
    try:
        eksekusi("DELETE FROM users WHERE id_user = %s", (id_user,))
        return True, "Akun dihapus."
    except Exception as e:
        return False, f"Gagal menghapus akun: {e}"


# ---------------------------------------------------------------------------
# Kueri data
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def model_utama_id() -> int:
    df = kueri("SELECT id_model FROM dim_model WHERE COALESCE(pembanding, FALSE) = FALSE ORDER BY id_model LIMIT 1")
    if not df.empty: return int(df.iloc[0]["id_model"])
    df2 = kueri("SELECT MIN(id_model) AS id_min FROM fact_sentimen")
    return int(df2.iloc[0]["id_min"]) if not df2.empty else 1


@st.cache_data(ttl=300, show_spinner=False)
def daftar_model() -> list:
    df = kueri("SELECT nama_model FROM dim_model ORDER BY nama_model")
    return df["nama_model"].tolist()


@st.cache_data(ttl=300, show_spinner=False)
def daftar_tahun() -> list:
    df = kueri(
        "SELECT DISTINCT w.tahun AS tahun FROM fact_sentimen f "
        "JOIN dim_waktu w ON w.id_waktu = f.id_waktu ORDER BY w.tahun"
    )
    return [int(t) for t in df["tahun"].dropna().unique()]


@st.cache_data(ttl=300, show_spinner=False)
def ringkasan_global() -> dict:
    idm = model_utama_id()
    df = kueri(
        """
        SELECT a.nama_aplikasi AS aplikasi, s.label_sentimen AS label, COUNT(*) AS jumlah
        FROM fact_sentimen f
        JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi
        JOIN dim_sentimen s ON s.id_sentimen = f.id_sentimen
        WHERE f.id_model = %s
        GROUP BY a.nama_aplikasi, s.label_sentimen
        """,
        (idm,),
    )
    df["label"] = df["label"].str.strip().str.title()
    total_rincian = df.groupby("aplikasi")["jumlah"].sum().reset_index().rename(columns={"jumlah": "total_app"})
    df = df.merge(total_rincian, on="aplikasi")
    total = int(total_rincian["total_app"].sum())
    positif = int(df[df["label"] == "Positif"]["jumlah"].sum())
    pos_pct = (positif / total * 100) if total else 0.0
    aplikasi = sorted(df["aplikasi"].unique())
    tgl = kueri("SELECT MAX(w.tanggal) AS mx FROM fact_sentimen f JOIN dim_waktu w ON w.id_waktu = f.id_waktu").iloc[0]["mx"]
    return {
        "total": total, "positif_pct": pos_pct,
        "jumlah_aplikasi": len(aplikasi), "aplikasi": aplikasi,
        "rincian": df, "tanggal_terbaru": tgl,
    }


@st.cache_data(ttl=300, show_spinner=False)
def metrik_model() -> pd.DataFrame:
    df = kueri(
        """
        SELECT a.nama_aplikasi AS aplikasi, m.nama_model AS model,
               s_akt.label_sentimen AS aktual, s_pre.label_sentimen AS prediksi,
               COUNT(*) AS n
        FROM fact_sentimen f
        JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi
        JOIN dim_model m ON m.id_model = f.id_model
        JOIN dim_sentimen s_akt ON s_akt.id_sentimen = f.id_sentimen
        JOIN dim_sentimen s_pre ON s_pre.id_sentimen = f.id_sentimen_prediksi
        WHERE f.data_uji = TRUE
        GROUP BY a.nama_aplikasi, m.nama_model, s_akt.label_sentimen, s_pre.label_sentimen
        """
    )
    if df.empty: return df
    df["aktual"] = df["aktual"].str.strip().str.title()
    df["prediksi"] = df["prediksi"].str.strip().str.title()
    return df


def hitung_metrik(cm: dict) -> dict:
    tp = cm.get(("Positif", "Positif"), 0)
    fn = cm.get(("Positif", "Negatif"), 0)
    fp = cm.get(("Negatif", "Positif"), 0)
    tn = cm.get(("Negatif", "Negatif"), 0)
    total = tp + fn + fp + tn
    acc = (tp + tn) / total if total else 0.0
    def _prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        r = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        return p, r, f1
    p_pos, r_pos, f1_pos = _prf(tp, fp, fn)
    p_neg, r_neg, f1_neg = _prf(tn, fn, fp)
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": acc,
        "precision_pos": p_pos, "recall_pos": r_pos, "f1_pos": f1_pos,
        "precision_neg": p_neg, "recall_neg": r_neg, "f1_neg": f1_neg,
        "macro_f1": (f1_pos + f1_neg) / 2,
    }


@st.cache_data(ttl=300, show_spinner=False)
def performa_semua() -> pd.DataFrame:
    df = metrik_model()
    if df.empty: return df
    baris = []
    for (app, model), grup in df.groupby(["aplikasi", "model"]):
        cm = {(a, p): int(n) for a, p, n in zip(grup["aktual"], grup["prediksi"], grup["n"])}
        baris.append({"aplikasi": app, "model": model, **hitung_metrik(cm)})
    df_perf = pd.DataFrame(baris)
    df_perf["waktu_latih"] = df_perf.apply(
        lambda r: WAKTU_LATIH.get((r["aplikasi"], r["model"]), None), axis=1
    )
    return df_perf


@st.cache_data(ttl=300, show_spinner=False)
def rentang_tanggal(aplikasi: str) -> tuple:
    idm = model_utama_id()
    if aplikasi == "Semua" or aplikasi == "Semua aplikasi":
        df = kueri(
            "SELECT MIN(w.tanggal) AS mn, MAX(w.tanggal) AS mx "
            "FROM fact_sentimen f JOIN dim_waktu w ON w.id_waktu = f.id_waktu WHERE f.id_model = %s",
            (idm,),
        )
    else:
        df = kueri(
            "SELECT MIN(w.tanggal) AS mn, MAX(w.tanggal) AS mx "
            "FROM fact_sentimen f JOIN dim_waktu w ON w.id_waktu = f.id_waktu "
            "JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi "
            "WHERE f.id_model = %s AND a.nama_aplikasi = %s",
            (idm, aplikasi),
        )
    return df.iloc[0]["mn"], df.iloc[0]["mx"]


def _id_model_untuk(nama_model: str):
    """None kalau 'Semua algoritma', atau id_model spesifik."""
    if not nama_model or nama_model == "Semua algoritma":
        return None
    df = kueri("SELECT id_model FROM dim_model WHERE nama_model = %s LIMIT 1", (nama_model,))
    if df.empty: return None
    return int(df.iloc[0]["id_model"])


@st.cache_data(ttl=300, show_spinner=False)
def sentimen_bulanan(aplikasi: str, dari, sampai, tahun, nama_model: str = "Semua algoritma") -> pd.DataFrame:
    """Jumlah ulasan per bulan per aplikasi per sentimen.
    Jika nama_model=Semua algoritma -> pakai label pelabelan (id_sentimen) dari model utama.
    Jika nama_model spesifik -> pakai hasil prediksi (id_sentimen_prediksi) dari model itu.
    """
    id_pilih = _id_model_untuk(nama_model)
    if id_pilih is None:
        idm = model_utama_id()
        kolom_sentimen = "f.id_sentimen"
    else:
        idm = id_pilih
        kolom_sentimen = "f.id_sentimen_prediksi"
    cond = []
    parm = [idm]
    if aplikasi != "Semua" and aplikasi != "Semua aplikasi":
        cond.append("a.nama_aplikasi = %s"); parm.append(aplikasi)
    if tahun != "Semua" and tahun != "Semua tahun":
        cond.append("w.tahun = %s"); parm.append(int(tahun))
    if dari and sampai:
        cond.append("w.tanggal BETWEEN %s AND %s"); parm.extend([dari, sampai])
    wh = (" AND " + " AND ".join(cond)) if cond else ""
    sql = f"""
        SELECT a.nama_aplikasi AS aplikasi,
               DATE_TRUNC('month', w.tanggal)::date AS bulan,
               s.label_sentimen AS label,
               COUNT(*) AS jumlah
        FROM fact_sentimen f
        JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi
        JOIN dim_sentimen s ON s.id_sentimen = {kolom_sentimen}
        JOIN dim_waktu w ON w.id_waktu = f.id_waktu
        WHERE f.id_model = %s {wh}
        GROUP BY a.nama_aplikasi, DATE_TRUNC('month', w.tanggal), s.label_sentimen
        ORDER BY DATE_TRUNC('month', w.tanggal)
    """
    df = kueri(sql, tuple(parm))
    if not df.empty:
        df["label"] = df["label"].str.strip().str.title()
    return df


@st.cache_data(ttl=300, show_spinner=False)
def sentimen_tersaring(aplikasi: str, dari, sampai, tahun, nama_model: str = "Semua algoritma") -> pd.DataFrame:
    id_pilih = _id_model_untuk(nama_model)
    if id_pilih is None:
        idm = model_utama_id()
        kolom_sentimen = "f.id_sentimen"
    else:
        idm = id_pilih
        kolom_sentimen = "f.id_sentimen_prediksi"
    cond = []
    parm = [idm]
    if aplikasi != "Semua" and aplikasi != "Semua aplikasi":
        cond.append("a.nama_aplikasi = %s"); parm.append(aplikasi)
    if tahun != "Semua" and tahun != "Semua tahun":
        cond.append("w.tahun = %s"); parm.append(int(tahun))
    if dari and sampai:
        cond.append("w.tanggal BETWEEN %s AND %s"); parm.extend([dari, sampai])
    wh = (" AND " + " AND ".join(cond)) if cond else ""
    sql = f"""
        SELECT a.nama_aplikasi AS aplikasi, s.label_sentimen AS label, COUNT(*) AS jumlah
        FROM fact_sentimen f
        JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi
        JOIN dim_sentimen s ON s.id_sentimen = {kolom_sentimen}
        JOIN dim_waktu w ON w.id_waktu = f.id_waktu
        WHERE f.id_model = %s {wh}
        GROUP BY a.nama_aplikasi, s.label_sentimen
    """
    df = kueri(sql, tuple(parm))
    if not df.empty: df["label"] = df["label"].str.strip().str.title()
    return df


@st.cache_data(ttl=60, show_spinner=False)
def riwayat_unggahan() -> pd.DataFrame:
    try:
        return kueri(
            """
            SELECT r.id, r.waktu, u.username, r.aplikasi, r.berkas,
                   r.jumlah_baris, r.status, r.catatan,
                   COALESCE(r.id_ulasan_awal, NULL) AS id_awal,
                   COALESCE(r.id_ulasan_akhir, NULL) AS id_akhir
            FROM riwayat_pelatihan r JOIN users u ON u.id_user = r.id_user
            ORDER BY r.waktu DESC LIMIT 100
            """
        )
    except Exception:
        # Fallback tanpa kolom id_awal/id_akhir
        try:
            df = kueri(
                """
                SELECT r.id, r.waktu, u.username, r.aplikasi, r.berkas,
                       r.jumlah_baris, r.status, r.catatan
                FROM riwayat_pelatihan r JOIN users u ON u.id_user = r.id_user
                ORDER BY r.waktu DESC LIMIT 100
                """
            )
            df["id_awal"] = None
            df["id_akhir"] = None
            return df
        except Exception:
            return pd.DataFrame()


def batalkan_unggahan(id_riwayat: int, id_awal, id_akhir, jumlah_baris=None, nama_tabel_ulasan: str = "ulasan") -> tuple:
    """Hapus data fact_sentimen + ulasan yang berasal dari unggahan ini.
    Return (sukses, pesan)."""
    # Fallback: kalau id_awal/akhir NULL (upload lama tanpa tracking), coba hapus N id_ulasan terbaru
    if (id_awal is None or id_akhir is None) and jumlah_baris:
        try:
            n = int(jumlah_baris)
            if n > 0:
                # Ambil N id_ulasan terbaru sebagai estimasi
                df_ids = kueri(f"SELECT id_ulasan FROM {nama_tabel_ulasan} ORDER BY id_ulasan DESC LIMIT %s", (n,))
                if not df_ids.empty:
                    ids = tuple(int(x) for x in df_ids["id_ulasan"].tolist())
                    if len(ids) == 1:
                        eksekusi("DELETE FROM fact_sentimen WHERE id_ulasan = %s", (ids[0],))
                        eksekusi(f"DELETE FROM {nama_tabel_ulasan} WHERE id_ulasan = %s", (ids[0],))
                    else:
                        eksekusi("DELETE FROM fact_sentimen WHERE id_ulasan IN %s", (ids,))
                        eksekusi(f"DELETE FROM {nama_tabel_ulasan} WHERE id_ulasan IN %s", (ids,))
                    eksekusi(
                        "UPDATE riwayat_pelatihan SET status = 'Dibatalkan', "
                        "catatan = COALESCE(catatan,'') || ' | Data unggahan dihapus (fallback: N terbaru).' "
                        "WHERE id = %s", (int(id_riwayat),),
                    )
                    return True, f"Berhasil menghapus {len(ids)} ulasan terbaru dan menandai Dibatalkan."
        except Exception as e:
            return False, f"Gagal fallback batalkan: {e}"
    if id_awal is None or id_akhir is None:
        try:
            eksekusi(
                "UPDATE riwayat_pelatihan SET status = 'Dibatalkan', "
                "catatan = COALESCE(catatan,'') || ' | Dihapus dari riwayat (tidak ada data terkait).' "
                "WHERE id = %s", (int(id_riwayat),),
            )
            return True, "Entri riwayat ditandai Dibatalkan (data tidak ada / tidak bisa dilacak)."
        except Exception as e:
            return False, f"Gagal memperbarui riwayat: {e}"
    try:
        awal, akhir = int(id_awal), int(id_akhir)
        eksekusi("DELETE FROM fact_sentimen WHERE id_ulasan BETWEEN %s AND %s", (awal, akhir))
        eksekusi(f"DELETE FROM {nama_tabel_ulasan} WHERE id_ulasan BETWEEN %s AND %s", (awal, akhir))
        eksekusi(
            "UPDATE riwayat_pelatihan SET status = 'Dibatalkan', "
            "catatan = COALESCE(catatan,'') || ' | Data unggahan dihapus oleh Admin.' "
            "WHERE id = %s", (int(id_riwayat),),
        )
        return True, f"Berhasil menghapus data (id_ulasan {awal}–{akhir}) dan menandai Dibatalkan."
    except Exception as e:
        return False, f"Gagal membatalkan: {e}"


@st.cache_data(ttl=30, show_spinner=False)
def daftar_pengguna() -> pd.DataFrame:
    try:
        return kueri("SELECT id_user AS id, username, role AS peran FROM users ORDER BY id_user")
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Komponen
# ---------------------------------------------------------------------------
def page_title(judul: str, subjudul: str = "") -> None:
    user = st.session_state.get("user") or {}
    try:
        tgl = ringkasan_global()["tanggal_terbaru"]
        tgl_str = tgl.strftime("%d/%m/%Y") if pd.notna(tgl) else "-"
    except Exception:
        tgl_str = "-"
    meta = ""
    if user:
        meta = (
            f'<div class="hdr-meta" style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap;">'
            f'<span style="background:#EEF2F7; color:#1D3F6E; border-radius:4px; padding:0.25rem 0.6rem; font-size:0.78rem; font-weight:600;">'
            f'Data s.d. {tgl_str}</span>'
            f'<span style="background:#0B2545; color:#FFFFFF; border-radius:4px; padding:0.25rem 0.6rem; font-size:0.78rem; font-weight:600;">'
            f'{user.get("username", "")} · {user.get("role", "")}</span></div>'
        )
    st.markdown(
        f'<div style="display:flex; justify-content:space-between; align-items:flex-end; gap:1rem; flex-wrap:wrap; '
        f'border-bottom:2px solid #DCE3EB; padding:0.4rem 0 0.8rem 0; margin-bottom:1.2rem;">'
        f'<div>'
        f'<div style="color:#8A97A8; font-size:0.72rem; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;">'
        f'Dashboard Analisis Sentimen &rsaquo; {judul}</div>'
        f'<div style="color:#0B2545; font-size:1.6rem; font-weight:800; letter-spacing:-0.01em; margin-top:0.15rem;">{judul}</div>'
        + (f'<div style="color:#5B6B7F; font-size:0.9rem; margin-top:0.1rem;">{subjudul}</div>' if subjudul else '')
        + f'</div>{meta}</div>',
        unsafe_allow_html=True,
    )


def metrik_kecil(label: str, nilai: str, sub: str = "", warna_aksen: str = "#1D3F6E", ikon: str = "") -> None:
    # Inline style supaya pasti applied walau CSS class tidak loading
    bg_tint = warna_aksen + "15"  # tint muda (hex alpha)
    ikon_html = (
        f'<div style="display:inline-flex; align-items:center; justify-content:center; '
        f'width:34px; height:34px; border-radius:10px; '
        f'background:{bg_tint}; color:{warna_aksen}; font-size:1.1rem; '
        f'float:right; margin-top:-0.2rem;">{ikon}</div>'
        if ikon else ""
    )
    st.markdown(
        f'<div style="background:#FFFFFF; padding:0.95rem 1.1rem; border-radius:8px; '
        f'border:1px solid #DCE3EB; position:relative; overflow:hidden; '
        f'border-left:5px solid {warna_aksen}; margin-bottom:0.5rem; box-shadow:0 1px 2px rgba(11,37,69,0.06);">'
        f'{ikon_html}'
        f'<div style="color:#64748B; font-size:0.73rem; font-weight:600; '
        f'text-transform:uppercase; letter-spacing:0.4px;">{label}</div>'
        f'<div style="font-size:1.5rem; font-weight:800; color:#0B2545; '
        f'margin-top:0.3rem; line-height:1.1;">{nilai}</div>'
        f'<div style="color:#94A3B8; font-size:0.78rem; margin-top:0.2rem;">{sub or "&nbsp;"}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def kartu_aplikasi(nama: str, positif: int, negatif: int, total: int) -> None:
    pct = (positif / total * 100) if total else 0
    warna = warna_aplikasi(nama)
    warna_tint = warna + "10"
    pct_str = f"{pct:.1f}%".replace(".", ",")
    pos_str = f"{positif:,}".replace(",", ".")
    neg_str = f"{negatif:,}".replace(",", ".")
    tot_str = f"{total:,}".replace(",", ".")
    st.markdown(
        f'<div style="background:#FFFFFF; padding:0.9rem 1rem; border-radius:12px; '
        f'border:1px solid #E2E8F0; border-left:4px solid {warna}; '
        f'background-image:linear-gradient(135deg, {warna_tint} 0%, transparent 60%);">'
        f'<div style="font-size:1.05rem; font-weight:700; color:{warna}; '
        f'margin-bottom:0.3rem;">{nama}</div>'
        f'<div style="font-size:1.6rem; font-weight:800; color:{HD_DARK}; '
        f'line-height:1; margin:0.1rem 0;">{pct_str}'
        f'<span style="font-size:0.8rem; color:#64748B; font-weight:500; margin-left:0.3rem;">positif</span></div>'
        f'<div style="display:flex; height:6px; border-radius:3px; overflow:hidden; '
        f'margin:0.5rem 0 0.4rem 0; background:#F1F5F9;">'
        f'<div style="width:{pct}%; background:{POS};"></div>'
        f'<div style="width:{100-pct}%; background:{NEG};"></div>'
        f'</div>'
        f'<div style="font-size:0.75rem; color:#64748B;">'
        f'<b style="color:{POS};">{pos_str}</b> positif · '
        f'<b style="color:{NEG};">{neg_str}</b> negatif · '
        f'<span style="color:#94A3B8;">{tot_str} ulasan</span>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


@contextmanager
def kartu(judul: str = ""):
    """Membungkus semua komponen Streamlit di dalamnya sebagai satu kartu."""
    with st.container(border=True):
        if judul:
            st.markdown(
                f'<div style="color:#0B2545; font-weight:700; font-size:1rem; '
                f'margin-bottom:0.9rem; padding-left:0.6rem; border-left:3px solid #1D3F6E;">{judul}</div>',
                unsafe_allow_html=True,
            )
        yield


def mulai_kartu(judul: str) -> None:
    """Dipertahankan hanya untuk kompatibilitas; gunakan `with kartu()`."""
    st.markdown(f'<div class="kartu"><div class="kartu-judul">{judul}</div>', unsafe_allow_html=True)


def tutup_kartu() -> None:
    st.markdown('</div>', unsafe_allow_html=True)


def info_biru(teks: str) -> None:
    st.markdown(f'<div class="info-biru">{teks}</div>', unsafe_allow_html=True)



def flash(jenis: str, pesan: str) -> None:
    """Simpan pesan agar tetap tampil setelah st.rerun()."""
    st.session_state.setdefault("_flash", []).append((jenis, pesan))


def tampilkan_flash() -> None:
    for jenis, pesan in st.session_state.pop("_flash", []):
        if jenis == "success": st.success(pesan)
        elif jenis == "error": st.error(pesan)
        elif jenis == "warning": st.warning(pesan)
        else: info_biru(pesan)


def banner_insight(teks_html: str) -> None:
    st.markdown(f'<div class="banner-insight">{teks_html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Halaman: Ringkasan
# ---------------------------------------------------------------------------
def halaman_ringkasan() -> None:
    page_title("Ringkasan Insight Utama", "Pantauan sentimen pengguna aplikasi media sosial")
    data = ringkasan_global()
    tgl_str = data["tanggal_terbaru"].strftime("%d/%m/%Y") if pd.notna(data["tanggal_terbaru"]) else "-"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metrik_kecil("Total ulasan dianalisis",
                     f"{data['total']:,}".replace(",", "."),
                     f"{data['jumlah_aplikasi']} aplikasi",
                     warna_aksen="#1D3F6E")
    with k2:
        metrik_kecil("Rata-rata sentimen positif",
                     f"{data['positif_pct']:.1f}%".replace(".", ","),
                     "dari seluruh ulasan",
                     warna_aksen="#2F5D8C")
    with k3:
        metrik_kecil("Model terbaik", "SVM",
                     "berdasarkan macro-F1",
                     warna_aksen="#5B6B7F")
    with k4:
        metrik_kecil("Data terakhir", tgl_str,
                     "tanggal ulasan terbaru",
                     warna_aksen="#5B6B7F")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)

    rincian = data["rincian"]
    pos_app = rincian[rincian["label"] == "Positif"].copy()
    pos_app["pct"] = (pos_app["jumlah"] / pos_app["total_app"] * 100).round(1)
    pos_app = pos_app.sort_values("aplikasi")

    col_bar, col_pie = st.columns([1.1, 1])
    with col_bar:
        with kartu("Persentase Sentimen Positif per Aplikasi"):
            warna_app = [warna_aplikasi(a) for a in pos_app["aplikasi"]]
            fig = go.Figure(go.Bar(
                x=pos_app["pct"], y=pos_app["aplikasi"], orientation="h",
                marker_color=warna_app,
                text=pos_app["pct"].apply(lambda v: f"{v:.1f}%".replace(".", ",")),
                textposition="outside", textfont=dict(size=12, color=HD_DARK, family="Inter"),
            ))
            fig.update_layout(
                xaxis=dict(range=[0, 100], title="% positif", showgrid=True, gridcolor="#F1F5F9"),
                yaxis=dict(title="", tickfont=dict(size=13, family="Inter")),
                height=280, margin=dict(l=10, r=40, t=10, b=30),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_pie:
        with kartu("Distribusi Sentimen Keseluruhan"):
            pos_total = int(rincian[rincian["label"] == "Positif"]["jumlah"].sum())
            neg_total = int(rincian[rincian["label"] == "Negatif"]["jumlah"].sum())
            fig = go.Figure(data=[go.Pie(
                labels=[f"Positif ({pos_total:,})".replace(",", "."),
                        f"Negatif ({neg_total:,})".replace(",", ".")],
                values=[pos_total, neg_total],
                marker=dict(colors=[POS, NEG], line=dict(color="white", width=3)),
                hole=0.6, textinfo="none",
            )])
            fig.update_layout(
                margin=dict(l=20, r=20, t=10, b=30), height=280,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5, font=dict(size=12, family="Inter")),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown('<div style="color:#0B2545; font-weight:700; font-size:1rem; margin:0.6rem 0 0.6rem 0; padding-left:0.6rem; border-left:3px solid #1D3F6E;">Rincian per Aplikasi</div>', unsafe_allow_html=True)
    cols = st.columns(len(data["aplikasi"]))
    for i, app in enumerate(data["aplikasi"]):
        sub = rincian[rincian["aplikasi"] == app]
        positif = int(sub[sub["label"] == "Positif"]["jumlah"].sum())
        negatif = int(sub[sub["label"] == "Negatif"]["jumlah"].sum())
        total = int(sub["total_app"].max()) if not sub.empty else (positif + negatif)
        with cols[i]: kartu_aplikasi(app, positif, negatif, total)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with kartu("Insight Utama"):
        if len(pos_app) >= 1:
            tgi = pos_app.sort_values("pct", ascending=False).iloc[0]
            trd = pos_app.sort_values("pct", ascending=True).iloc[0]
            t1 = f"{tgi['pct']:.1f}%".replace(".", ",")
            t2 = f"{trd['pct']:.1f}%".replace(".", ",")
            st.markdown(
                f'<div class="insight"><div class="insight-dot"></div>'
                f'<div class="insight-text"><b>{tgi["aplikasi"]}</b> memiliki proporsi sentimen positif tertinggi '
                f'({t1}), sedangkan <b>{trd["aplikasi"]}</b> terendah ({t2}).</div></div>',
                unsafe_allow_html=True,
            )
        perf = performa_semua()
        for app in data["aplikasi"]:
            sub_app = perf[perf["aplikasi"] == app].sort_values("macro_f1", ascending=False)
            if not sub_app.empty:
                tb = sub_app.iloc[0]
                f1 = f"{tb['macro_f1']:.4f}".replace(".", ",")
                st.markdown(
                    f'<div class="insight"><div class="insight-dot"></div>'
                    f'<div class="insight-text">Pada <b>{app}</b>, model terbaik adalah <b>{tb["model"]}</b> (macro-F1 {f1}).</div></div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# Halaman: Perbandingan Sentimen
# ---------------------------------------------------------------------------


def _reset_filter() -> None:
    """Kembalikan semua filter Perbandingan Sentimen ke kondisi awal."""
    st.session_state["fs_app"] = "Semua aplikasi"
    st.session_state["fs_tahun"] = "Semua tahun"
    st.session_state["fs_dari"] = None
    st.session_state["fs_sampai"] = None
    st.session_state["fs_model"] = "Semua algoritma"


def halaman_sentimen() -> None:
    page_title("Perbandingan Sentimen", "Analisis proporsi sentimen antar aplikasi dan selang waktu")
    data = ringkasan_global()

    with kartu("Filter"):
        c1, c2, c3, c4 = st.columns([1.2, 1, 1, 1])
        with c1:
            aplikasi = st.selectbox("Aplikasi", ["Semua aplikasi"] + data["aplikasi"], key="fs_app")
        with c2:
            tahun_opsi = ["Semua tahun"] + [str(t) for t in daftar_tahun()]
            tahun = st.selectbox("Tahun", tahun_opsi, key="fs_tahun")
        mn, mx = rentang_tanggal(aplikasi)
        with c3:
            dari = st.date_input("Dari tanggal", value=None, min_value=mn, max_value=mx,
                                 key="fs_dari", format="DD/MM/YYYY")
        with c4:
            sampai = st.date_input("Sampai tanggal", value=None, min_value=mn, max_value=mx,
                                   key="fs_sampai", format="DD/MM/YYYY")

        c6, c7 = st.columns([3, 1])
        with c6:
            model_opsi = ["Semua algoritma"] + daftar_model()
            model = st.selectbox("Algoritma", model_opsi, key="fs_model")
        with c7:
            st.write("")
            st.write("")
            st.button("Atur ulang", use_container_width=True, on_click=_reset_filter)

    if dari and sampai and dari > sampai:
        st.error("Tanggal 'Dari' tidak boleh lebih besar dari 'Sampai'.")
        return

    df = sentimen_tersaring(aplikasi, dari, sampai, tahun, model)
    if df.empty:
        st.warning("Tidak ada ulasan pada filter ini.")
        return
    pivot = df.pivot(index="aplikasi", columns="label", values="jumlah").fillna(0)
    for k in ["Positif", "Negatif"]:
        if k not in pivot.columns: pivot[k] = 0
    pivot["Total"] = pivot["Positif"] + pivot["Negatif"]
    pivot["Pos_pct"] = (pivot["Positif"] / pivot["Total"] * 100).round(1)
    pivot["Neg_pct"] = (pivot["Negatif"] / pivot["Total"] * 100).round(1)
    pivot = pivot.reset_index()

    # --- Kartu KPI: semua angka mengikuti filter yang dipilih ---
    total_f = int(pivot["Total"].sum())
    pos_f = int(pivot["Positif"].sum())
    neg_f = int(pivot["Negatif"].sum())
    pos_pct_f = (pos_f / total_f * 100) if total_f else 0.0
    neg_pct_f = (neg_f / total_f * 100) if total_f else 0.0
    if dari and sampai:
        periode_kpi = f"{dari.strftime('%d/%m/%Y')} – {sampai.strftime('%d/%m/%Y')}"
    elif tahun != "Semua tahun":
        periode_kpi = f"tahun {tahun}"
    else:
        periode_kpi = "seluruh periode"
    app_kpi = "semua aplikasi" if aplikasi == "Semua aplikasi" else aplikasi
    _fmt_angka = lambda v: f"{v:,}".replace(",", ".")
    _fmt_pct = lambda v: f"{v:.1f}%".replace(".", ",")

    ada_banyak_app = len(pivot) >= 2
    kolom_kpi = st.columns(4 if ada_banyak_app else 3)
    with kolom_kpi[0]:
        metrik_kecil("Total ulasan", _fmt_angka(total_f),
                     f"{app_kpi}, {periode_kpi}", warna_aksen="#1D3F6E")
    with kolom_kpi[1]:
        metrik_kecil("Sentimen positif", _fmt_pct(pos_pct_f),
                     f"{_fmt_angka(pos_f)} ulasan", warna_aksen="#2F5D8C")
    with kolom_kpi[2]:
        metrik_kecil("Sentimen negatif", _fmt_pct(neg_pct_f),
                     f"{_fmt_angka(neg_f)} ulasan", warna_aksen="#A8875A")
    if ada_banyak_app:
        with kolom_kpi[3]:
            top = pivot.sort_values("Pos_pct", ascending=False).iloc[0]
            metrik_kecil("Paling positif", str(top["aplikasi"]),
                         f"{_fmt_pct(float(top['Pos_pct']))} positif", warna_aksen="#5B6B7F")
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    if len(pivot) >= 2:
        tgi = pivot.sort_values("Pos_pct", ascending=False).iloc[0]
        trd = pivot.sort_values("Pos_pct", ascending=True).iloc[0]
        selisih = tgi["Pos_pct"] - trd["Pos_pct"]
        periode = f"tahun {tahun}" if tahun != "Semua tahun" else "seluruh periode"
        sumber_teks = (
            "hasil pelabelan (semua ulasan)"
            if model == "Semua algoritma"
            else f"prediksi algoritma {model}"
        )
        banner_insight(
            f"<b>Pada {periode}</b> berdasarkan <b>{sumber_teks}</b>, sentimen positif tertinggi ada pada "
            f"<b>{tgi['aplikasi']}</b> ({str(tgi['Pos_pct']).replace('.', ',')}%), "
            f"sedangkan terendah <b>{trd['aplikasi']}</b> ({str(trd['Pos_pct']).replace('.', ',')}%). "
            f"Selisih {str(round(selisih, 1)).replace('.', ',')} poin."
        )

    col_a, col_b = st.columns(2)
    with col_a:
        with kartu("Proporsi Sentimen Positif vs Negatif"):
            fig = go.Figure()
            fig.add_trace(go.Bar(
                name="Positif", x=pivot["aplikasi"], y=pivot["Pos_pct"], marker_color=POS,
            ))
            fig.add_trace(go.Bar(
                name="Negatif", x=pivot["aplikasi"], y=pivot["Neg_pct"], marker_color=NEG,
            ))
            fig.update_layout(
                barmode="stack",
                xaxis=dict(title="", tickfont=dict(size=13, family="Inter")),
                yaxis=dict(title="", range=[0, 100], ticksuffix="%", tickfont=dict(size=11, family="Inter"),
                           showgrid=True, gridcolor="#F1F5F9"),
                height=380, margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with col_b:
        with kartu("Tren Jumlah Ulasan per Bulan"):
            tren = sentimen_bulanan(aplikasi, dari, sampai, tahun, model)
            if tren.empty:
                st.caption("Tidak ada data untuk filter ini.")
            else:
                fig = go.Figure()
                for app in sorted(tren["aplikasi"].unique()):
                    warna = warna_aplikasi(app)
                    pos_s = tren[(tren["aplikasi"] == app) & (tren["label"] == "Positif")].sort_values("bulan")
                    neg_s = tren[(tren["aplikasi"] == app) & (tren["label"] == "Negatif")].sort_values("bulan")
                    fig.add_trace(go.Scatter(
                        x=pos_s["bulan"], y=pos_s["jumlah"], mode="lines+markers",
                        name=app, legendgroup=app,
                        line=dict(color=warna, width=2.8, shape="spline", smoothing=0.8),
                        marker=dict(size=8, color=warna, line=dict(color="white", width=1.5)),
                        hovertemplate=f"<b>{app}</b> · Positif<br>%{{x|%b %Y}}<br>%{{y:,}} ulasan<extra></extra>",
                    ))
                    fig.add_trace(go.Scatter(
                        x=neg_s["bulan"], y=neg_s["jumlah"], mode="lines+markers",
                        name=app, legendgroup=app, showlegend=False,
                        line=dict(color=warna, width=2.2, dash="dash", shape="spline", smoothing=0.8),
                        marker=dict(size=8, color="white", line=dict(color=warna, width=2)),
                        hovertemplate=f"<b>{app}</b> · Negatif<br>%{{x|%b %Y}}<br>%{{y:,}} ulasan<extra></extra>",
                    ))
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker=dict(size=10, color="#334155", line=dict(color="white", width=1.5)),
                    name="Positif", legendgroup="legend_sym",
                ))
                fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="markers",
                    marker=dict(size=10, color="white", line=dict(color="#334155", width=2)),
                    name="Negatif", legendgroup="legend_sym",
                ))
                fig.update_layout(
                    xaxis=dict(
                        title="",
                        tickfont=dict(size=10, family="Inter", color="#475569"),
                        showgrid=True, gridcolor="#F1F5F9",
                        tickformat="%b %Y",
                        dtick="M1",
                        tickangle=-45,
                        showline=True, linecolor="#CBD5E1",
                    ),
                    yaxis=dict(title="", tickfont=dict(size=11, family="Inter", color="#475569"), showgrid=True, gridcolor="#F1F5F9",
                               tickformat=",d", separatethousands=True),
                    height=460, margin=dict(l=10, r=10, t=10, b=150),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.48, xanchor="center", x=0.5, font=dict(size=11, family="Inter")),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    hovermode="x unified",
                )
                st.plotly_chart(fig, use_container_width=True)


    # ============================================================
    # KARTU BARU: Perbandingan Prediksi CNB vs SVM per Aplikasi
    # Hanya muncul kalau filter algoritma = "Semua algoritma"
    # ============================================================
    if model == "Semua algoritma":
        with kartu("Perbandingan Prediksi CNB vs SVM per Aplikasi"):
            st.caption(
                "Grafik ini membandingkan hasil prediksi **Complement Naive Bayes (CNB)** vs "
                "**Linear SVM** pada aplikasi yang sama, untuk melihat perbedaan karakteristik "
                "kedua algoritma dalam melabeli ulasan positif dan negatif."
            )
            model_list = daftar_model()
            if len(model_list) < 2:
                st.info("Perbandingan membutuhkan minimal 2 model. Saat ini hanya tersedia: "
                        + ", ".join(model_list))
            else:
                df_per_model = []
                for m in model_list:
                    tmp = sentimen_tersaring(aplikasi, dari, sampai, tahun, m).copy()
                    if not tmp.empty:
                        tmp["model"] = m
                        df_per_model.append(tmp)
                if not df_per_model:
                    st.info("Tidak ada data prediksi untuk filter ini.")
                else:
                    df_cmp = pd.concat(df_per_model, ignore_index=True)
                    fig_cmp = go.Figure()

                    def _kode_pendek(nm):
                        """CNB atau SVM dari nama panjang."""
                        if "bayes" in nm.lower() or "cnb" in nm.lower() or "nb" in nm.lower().split():
                            return "CNB"
                        if "svm" in nm.lower() or "svc" in nm.lower():
                            return "SVM"
                        return nm

                    # Palette: CNB pakai nuansa biru, SVM pakai nuansa abu
                    # Positif = warna terang/soft, Negatif = warna gelap/tua
                    palette = {
                        ("CNB", "Positif"): "#6C8EB5",   # biru muda
                        ("CNB", "Negatif"): "#1D3F6E",   # biru tua
                        ("SVM", "Positif"): "#9AA8B8",   # abu muda
                        ("SVM", "Negatif"): "#4A5868",   # abu tua
                    }

                    for mdl in model_list:
                        for lbl in ["Positif", "Negatif"]:
                            sub_d = df_cmp[(df_cmp["model"] == mdl) & (df_cmp["label"] == lbl)]
                            if sub_d.empty:
                                continue
                            kode = _kode_pendek(mdl)
                            warna_bar = palette.get((kode, lbl), "#64748B")
                            fig_cmp.add_trace(go.Bar(
                                name=f"{kode} – {lbl}",
                                x=sub_d["aplikasi"],
                                y=sub_d["jumlah"],
                                marker_color=warna_bar,
                                text=sub_d["jumlah"].apply(lambda v: f"{int(v):,}".replace(",", ".")),
                                textposition="outside",
                                textfont=dict(size=10, family="Inter"),
                            ))
                    fig_cmp.update_layout(
                        barmode="group",
                        xaxis=dict(title="", tickfont=dict(size=12, family="Inter"), showgrid=False),
                        yaxis=dict(title="Jumlah Ulasan",
                                   tickfont=dict(size=11, family="Inter"),
                                   tickformat=",d", separatethousands=True,
                                   showgrid=True, gridcolor="#F1F5F9"),
                        height=420, margin=dict(l=10, r=10, t=30, b=10),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                    xanchor="center", x=0.5, title=""),
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_cmp, use_container_width=True,
                                    config={"displayModeBar": False})
                    # Insight dinamis: pakai nama model actual dari daftar_model()
                    insight_html = "<ul style='margin:0.5rem 0 0 1.2rem; padding:0; color:#334155; font-size:0.88rem;'>"
                    def _nama_pendek(nm):
                        """Ubah 'Naive Bayes (Complement)' -> 'CNB', 'SVM (kernel linear)' -> 'SVM'."""
                        if "bayes" in nm.lower() or "cnb" in nm.lower():
                            return "CNB"
                        if "svm" in nm.lower() or "svc" in nm.lower():
                            return "SVM"
                        return nm
                    for app_n in sorted(df_cmp["aplikasi"].unique()):
                        rangkuman = []
                        for mdl in model_list:
                            pos_c = df_cmp[(df_cmp["aplikasi"] == app_n) & (df_cmp["model"] == mdl) & (df_cmp["label"] == "Positif")]["jumlah"].sum()
                            total_c = df_cmp[(df_cmp["aplikasi"] == app_n) & (df_cmp["model"] == mdl)]["jumlah"].sum()
                            pct_c = (pos_c / total_c * 100) if total_c else 0
                            rangkuman.append((_nama_pendek(mdl), pct_c))
                        if len(rangkuman) >= 2:
                            m1, p1 = rangkuman[0]
                            m2, p2 = rangkuman[1]
                            beda = p2 - p1
                            if abs(beda) < 0.1:
                                tanda = "setara"
                            elif beda > 0:
                                tanda = "lebih tinggi"
                            else:
                                tanda = "lebih rendah"
                            insight_html += (
                                f"<li><b>{app_n}</b>: {m1} memprediksi positif {p1:.1f}%, "
                                f"{m2} memprediksi positif {p2:.1f}% "
                                f"({tanda} {abs(beda):.1f} poin dari {m1}).</li>"
                            )
                        else:
                            parts = ", ".join(f"{m}: {p:.1f}%" for m, p in rangkuman)
                            insight_html += f"<li><b>{app_n}</b>: {parts} positif.</li>"
                    insight_html += "</ul>"
                    st.markdown(
                        f'<div style="padding:0.8rem 1rem; background:#F4F6F9; border-left:4px solid #1D3F6E; border-radius:8px; margin-top:0.8rem;">'
                        f'<div style="color:#64748B; font-size:0.75rem; text-transform:uppercase; letter-spacing:0.5px; font-weight:600; margin-bottom:0.3rem;">Insight Perbandingan</div>'
                        f'{insight_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        "**Catatan**: filter di atas pengaruh ke chart ini juga. "
                        "Untuk lihat perbandingan semua data, pilih **'Semua aplikasi'** dan **'Semua tahun'**."
                    )

    with kartu("Rincian"):
        tampil = pivot[["aplikasi", "Positif", "Negatif", "Total", "Pos_pct"]].copy()
        tampil.columns = ["Aplikasi", "Positif", "Negatif", "Total", "% Positif"]
        tampil["Positif"] = tampil["Positif"].astype(int).map(lambda v: f"{v:,}".replace(",", "."))
        tampil["Negatif"] = tampil["Negatif"].astype(int).map(lambda v: f"{v:,}".replace(",", "."))
        tampil["Total"] = tampil["Total"].astype(int).map(lambda v: f"{v:,}".replace(",", "."))
        tampil["% Positif"] = tampil["% Positif"].map(lambda v: f"{v:.1f}%".replace(".", ","))
        st.table(tampil)
        
        unduh = pivot[["aplikasi", "Positif", "Negatif", "Total", "Pos_pct"]].copy()
        unduh.columns = ["Aplikasi", "Positif", "Negatif", "Total", "% Positif"]
        unduh[["Positif", "Negatif", "Total"]] = unduh[["Positif", "Negatif", "Total"]].astype(int)
        unduh["% Positif"] = unduh["% Positif"].round(1)
        st.download_button(
            label="Unduh Rincian (CSV)",
            data=unduh.to_csv(index=False).encode("utf-8"),
            file_name="rincian_sentimen.csv",
            mime="text/csv",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Halaman: Performa Algoritma
# ---------------------------------------------------------------------------
def render_cm_mini(tp, fn, fp, tn, judul, acc):
    total = tp + fn + fp + tn
    pct_tp = (tp / total * 100) if total else 0.0
    pct_fn = (fn / total * 100) if total else 0.0
    pct_fp = (fp / total * 100) if total else 0.0
    pct_tn = (tn / total * 100) if total else 0.0
    acc_s = f"{acc:.2f}%".replace(".", ",")
    tp_s = f"{tp:,}".replace(",", ".")
    fn_s = f"{fn:,}".replace(",", ".")
    fp_s = f"{fp:,}".replace(",", ".")
    tn_s = f"{tn:,}".replace(",", ".")
    total_s = f"{total:,}".replace(",", ".")
    pct_tp_s = f"{pct_tp:.1f}%".replace(".", ",")
    pct_fn_s = f"{pct_fn:.1f}%".replace(".", ",")
    pct_fp_s = f"{pct_fp:.1f}%".replace(".", ",")
    pct_tn_s = f"{pct_tn:.1f}%".replace(".", ",")
    cell_benar = "background:#1D3F6E; color:white;"
    cell_salah = "background:#DCE3EB; color:#1F2D3D;"
    html = (
        f'<div style="background:white; border:1px solid #E2E8F0; border-radius:10px; padding:0.9rem 1rem; margin-bottom:0.7rem;">'
        f'<div style="color:#0B2545; font-weight:700; font-size:0.9rem;">{judul}</div>'
        f'<div style="color:#64748B; font-size:0.74rem; margin-bottom:0.6rem;">Akurasi {acc_s} · total {total_s}</div>'
        '<table style="width:100%; border-collapse:separate; border-spacing:3px; font-family:Inter;">'
        '<tr>'
        '<td style="width:60px;"></td>'
        '<td colspan="2" style="text-align:center; font-size:0.65rem; color:#64748B; text-transform:uppercase; letter-spacing:0.4px; padding-bottom:0.2rem; font-weight:600;">Prediksi</td>'
        '</tr>'
        '<tr>'
        '<td></td>'
        '<td style="text-align:center; font-size:0.72rem; color:#0B2545; font-weight:600; padding:0.15rem;">Positif</td>'
        '<td style="text-align:center; font-size:0.72rem; color:#0B2545; font-weight:600; padding:0.15rem;">Negatif</td>'
        '</tr>'
        '<tr>'
        '<td style="text-align:right; font-size:0.7rem; color:#0B2545; font-weight:600; padding-right:0.4rem;">Aktual<br>Positif</td>'
        f'<td style="{cell_benar} text-align:center; padding:0.55rem 0.3rem; border-radius:6px;">'
        f'<div style="font-size:1rem; font-weight:700; line-height:1;">{tp_s}</div>'
        f'<div style="font-size:0.62rem; opacity:0.9; margin-top:0.15rem;">TP · {pct_tp_s}</div></td>'
        f'<td style="{cell_salah} text-align:center; padding:0.55rem 0.3rem; border-radius:6px;">'
        f'<div style="font-size:1rem; font-weight:700; line-height:1;">{fn_s}</div>'
        f'<div style="font-size:0.62rem; opacity:0.9; margin-top:0.15rem;">FN · {pct_fn_s}</div></td>'
        '</tr>'
        '<tr>'
        '<td style="text-align:right; font-size:0.7rem; color:#0B2545; font-weight:600; padding-right:0.4rem;">Aktual<br>Negatif</td>'
        f'<td style="{cell_salah} text-align:center; padding:0.55rem 0.3rem; border-radius:6px;">'
        f'<div style="font-size:1rem; font-weight:700; line-height:1;">{fp_s}</div>'
        f'<div style="font-size:0.62rem; opacity:0.9; margin-top:0.15rem;">FP · {pct_fp_s}</div></td>'
        f'<td style="{cell_benar} text-align:center; padding:0.55rem 0.3rem; border-radius:6px;">'
        f'<div style="font-size:1rem; font-weight:700; line-height:1;">{tn_s}</div>'
        f'<div style="font-size:0.62rem; opacity:0.9; margin-top:0.15rem;">TN · {pct_tn_s}</div></td>'
        '</tr>'
        '</table></div>'
    )
    return html


def _th_cell(label):
    return f'<th style="padding:0.6rem 0.8rem; text-align:right; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.3px; color:#0B2545;">{label}</th>'


def tampilkan_performa_app(app: str, perf: pd.DataFrame, df_metrik: pd.DataFrame) -> None:
    sub = perf[perf["aplikasi"] == app].copy()
    if sub.empty:
        st.info(f"Tidak ada data performa untuk {app}.")
        return
    model_terbaik = sub.sort_values("macro_f1", ascending=False).iloc[0]["model"]

    # --- Hitung nilai MAX per kolom metrik ---
    kolom_metrik = ["accuracy", "precision_pos", "recall_pos", "f1_pos", "macro_f1"]
    max_per_kolom = {k: sub[k].max() for k in kolom_metrik}

    # Tabel metrik
    with kartu(f"Metrik Evaluasi — {app}"):
        header = (
            '<tr style="background:#F1F5F9;">'
            '<th style="padding:0.6rem 0.8rem; text-align:left; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.3px; color:#0B2545;">Algoritma</th>'
            + _th_cell("Accuracy") + _th_cell("Precision") + _th_cell("Recall")
            + _th_cell("F1") + _th_cell("Macro-F1")
            + '</tr>'
        )

        def _sel(val, kolom, formatter):
            """Return (text, extra_style) for a metric cell.
            Highlight dengan background kuning + bold hijau tua + 🏆 untuk nilai tertinggi."""
            teks = formatter(val)
            is_max = (pd.notna(val)) and (val == max_per_kolom[kolom])
            if is_max:
                extra_style = (
                    "background:#E9EEF5; color:#1D3F6E; "
                    "font-weight:700; border-radius:4px;"
                )
                teks = f'{teks} ▲'
            else:
                extra_style = ""
            return teks, extra_style

        def _fmt(v):
            return ("%.4f" % v).replace(".", ",")

        baris = []
        for _, r in sub.iterrows():
            terbaik = r["model"] == model_terbaik
            bg = "#EEF2F7" if terbaik else "transparent"
            warna = "#13315C" if terbaik else "#334155"
            tebal = "font-weight:600;" if terbaik else ""
            bintang = ' <span style="color:#5B6B7F; font-size:1rem;">★</span>' if terbaik else ""

            acc_t, acc_sty = _sel(r["accuracy"], "accuracy", _fmt)
            prec_t, prec_sty = _sel(r["precision_pos"], "precision_pos", _fmt)
            rec_t, rec_sty = _sel(r["recall_pos"], "recall_pos", _fmt)
            f1_t, f1_sty = _sel(r["f1_pos"], "f1_pos", _fmt)
            mf1_t, mf1_sty = _sel(r["macro_f1"], "macro_f1", _fmt)

            baris.append(
                f'<tr style="background:{bg}; color:{warna}; {tebal}">'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0;">{r["model"]}{bintang}</td>'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0; text-align:right; {acc_sty}">{acc_t}</td>'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0; text-align:right; {prec_sty}">{prec_t}</td>'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0; text-align:right; {rec_sty}">{rec_t}</td>'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0; text-align:right; {f1_sty}">{f1_t}</td>'
                f'<td style="padding:0.6rem 0.8rem; border-top:1px solid #E2E8F0; text-align:right; {mf1_sty}">{mf1_t}</td>'
                '</tr>'
            )
        # --- Tabel versi mobile: dibalik (baris = metrik, kolom = algoritma) agar muat di layar HP ---
        model_urut = list(sub["model"])
        th_m = 'padding:0.45rem 0.4rem; font-size:0.66rem; text-transform:uppercase; color:#0B2545; text-align:right;'
        head_m = (
            '<tr style="background:#F1F5F9;">'
            f'<th style="{th_m} text-align:left;">Metrik</th>'
            + "".join(
                f'<th style="{th_m}">{m}'
                + (' <span style="color:#5B6B7F;">★</span>' if m == model_terbaik else "")
                + '</th>'
                for m in model_urut
            )
            + '</tr>'
        )
        baris_m = []
        for kol, lab in [("accuracy", "Accuracy"), ("precision_pos", "Precision"),
                         ("recall_pos", "Recall"), ("f1_pos", "F1"), ("macro_f1", "Macro-F1")]:
            sel = ""
            for _, r in sub.iterrows():
                teks, sty = _sel(r[kol], kol, _fmt)
                bg = "background:#EEF2F7;" if r["model"] == model_terbaik else ""
                sel += (f'<td style="padding:0.45rem 0.4rem; border-top:1px solid #E2E8F0; '
                        f'text-align:right; white-space:nowrap; {bg} {sty}">{teks}</td>')
            baris_m.append(
                f'<tr><td style="padding:0.45rem 0.4rem; border-top:1px solid #E2E8F0; '
                f'font-weight:600; color:#334155;">{lab}</td>{sel}</tr>'
            )

        st.markdown(
            '<style>'
            '.perf-mob{display:none;}'
            '@media (max-width: 768px){.perf-desk{display:none !important;} .perf-mob{display:block !important;}}'
            '</style>'
            '<div class="perf-desk">'
            '<table style="width:100%; border-collapse:collapse; font-size:0.85rem; font-family:Inter;">'
            f'<thead>{header}</thead><tbody>{"".join(baris)}</tbody></table></div>'
            '<div class="perf-mob" style="width:100%; overflow-x:auto;">'
            '<table style="width:100%; border-collapse:collapse; font-size:0.8rem; font-family:Inter; table-layout:fixed;">'
            f'<thead>{head_m}</thead><tbody>{"".join(baris_m)}</tbody></table></div>',
            unsafe_allow_html=True,
        )

        # --- Caption penjelasan ---
        st.caption(
            "▲ = nilai tertinggi untuk metrik tersebut. "
            "★ pada baris = model terbaik secara keseluruhan (berdasarkan macro-F1)."
        )
    # Confusion matrix 2 model side by side (ukuran kecil)
    with kartu(f"Confusion Matrix — {app}"):
        sub_met = df_metrik[df_metrik["aplikasi"] == app]
        model_list = sorted(sub_met["model"].unique())
        cols = st.columns(2)
        for idx, model_nama in enumerate(model_list[:2]):
            sub_mm = sub_met[sub_met["model"] == model_nama]
            cm = {(a, p): int(n) for a, p, n in zip(sub_mm["aktual"], sub_mm["prediksi"], sub_mm["n"])}
            tp = cm.get(("Positif", "Positif"), 0); fn = cm.get(("Positif", "Negatif"), 0)
            fp = cm.get(("Negatif", "Positif"), 0); tn = cm.get(("Negatif", "Negatif"), 0)
            total = tp + fn + fp + tn
            acc = ((tp + tn) / total * 100) if total else 0.0
            with cols[idx]:
                st.markdown(render_cm_mini(tp, fn, fp, tn, model_nama, acc), unsafe_allow_html=True)
        st.caption("Sel biru tua: prediksi benar (TP/TN). Sel abu-abu: prediksi salah (FN/FP).")

    # Grafik macro-F1 khusus aplikasi ini
    with kartu(f"Perbandingan Macro-F1 — {app}"):
        fig = go.Figure()
        for _, r in sub.iterrows():
            warna_bar = HD_DARK if "svm" in r["model"].lower() else "#A9BCD3"
            label = f"{r['macro_f1']:.4f}".replace(".", ",")
            fig.add_trace(go.Bar(
                x=[r["model"]], y=[r["macro_f1"]],
                marker_color=warna_bar, text=label, textposition="outside",
                textfont=dict(size=12, family="Inter", color="#0B2545"),
                showlegend=False,
            ))
        fig.update_layout(
            xaxis=dict(title="", tickfont=dict(size=12, family="Inter")),
            yaxis=dict(range=[0, 1.1], title="Macro-F1", tickfont=dict(size=11, family="Inter"),
                       showgrid=True, gridcolor="#F1F5F9"),
            height=280, margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Rekomendasi
    tb = sub.sort_values("macro_f1", ascending=False).iloc[0]
    f1 = f"{tb['macro_f1']:.4f}".replace(".", ",")
    kedua = sub.sort_values("macro_f1", ascending=False).iloc[1] if len(sub) > 1 else None
    f1k = f"{kedua['macro_f1']:.4f}".replace(".", ",") if kedua is not None else ""
    selisih_v = (tb['macro_f1'] - kedua['macro_f1']) if kedua is not None else 0
    selisih_s = f"{selisih_v:.4f}".replace(".", ",") if kedua is not None else ""
    warna = warna_aplikasi(app)
    tambahan = (f" (selisih {selisih_s} vs {kedua['model']} {f1k})" if kedua is not None else "")
    st.markdown(
        f'<div style="padding:1rem 1.2rem; margin-top:0.5rem; border-left:4px solid {warna}; background:#F4F6F9; border-radius:8px;">'
        f'<div style="color:#64748B; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.5px; font-weight:600;">Rekomendasi Algoritma</div>'
        f'<div style="color:{HD_DARK}; font-weight:700; font-size:1.15rem; margin:0.3rem 0;">{tb["model"]} · macro-F1 {f1}</div>'
        f'<div style="color:#64748B; font-size:0.85rem;">Model terbaik untuk {app}{tambahan}.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def halaman_performa() -> None:
    page_title("Perbandingan Performa Algoritma", "Evaluasi Naive Bayes dan SVM per aplikasi")
    perf = performa_semua()
    df_metrik = metrik_model()
    if perf.empty or df_metrik.empty:
        st.info("Metrik performa belum tersedia pada fact_sentimen (data_uji).")
        return

    aplikasi_list = sorted(perf["aplikasi"].unique())
    tabs = st.tabs(aplikasi_list)
    for tab, app in zip(tabs, aplikasi_list):
        with tab:
            tampilkan_performa_app(app, perf, df_metrik)


# ---------------------------------------------------------------------------
# Halaman: Admin
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Halaman: Evaluasi (Top Keluhan & Pujian per Aplikasi)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def analisis_keluhan_pujian(aplikasi: str, label: str, top_n: int = 10) -> list:
    """Baca pre-computed CSV `keluhan_pujian.csv`.
    Super cepat karena tidak query DB + tidak compute vectorizer.
    Sudah menormalisasi variasi negasi (tidak/enggak/nggak/ga/gak)."""
    import os
    path = "keluhan_pujian.csv"
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
    except Exception:
        return []
    df_sub = df[(df["aplikasi"] == aplikasi) & (df["label"] == label)].copy()
    df_sub = df_sub.sort_values("rank").head(top_n)
    if df_sub.empty:
        return []
    hasil = []
    for _, r in df_sub.iterrows():
        sampel_str = str(r.get("sampel", ""))
        sampel = [s.strip() for s in sampel_str.split(" || ") if s.strip()]
        hasil.append({
            "frasa": r["frasa"],
            "jumlah": int(r["jumlah"]),
            "sampel": sampel[:3],
        })
    return hasil


def halaman_evaluasi() -> None:
    page_title("Top Keluhan & Pujian", "Insight langsung dari ulasan pengguna per aplikasi")

    # Intro
    st.markdown(
        '<div style="padding:0.9rem 1.2rem; background:#F1F4F8; border-left:4px solid #2F5D8C; border-radius:8px; margin-bottom:1rem;">'
        '<div style="color:#334155; font-size:0.88rem; line-height:1.55;">'
        'Halaman ini menyajikan <b>Top 10 Keluhan</b> dan <b>Top 10 Pujian</b> yang paling sering muncul pada ulasan pengguna, '
        'beserta <b>contoh ulasan asli</b>. Insight ini membantu memahami isu nyata yang dialami pengguna di setiap aplikasi.'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Tabs per aplikasi
    data = ringkasan_global()
    aplikasi_list = sorted(data["aplikasi"]) if data.get("aplikasi") else ["Instagram", "TikTok", "X"]
    tabs = st.tabs(aplikasi_list)

    for i, app in enumerate(aplikasi_list):
        with tabs[i]:
            col1, col2 = st.columns(2)

            # Top Keluhan (sentimen Negatif)
            with col1:
                with kartu(f"Top Keluhan — {app}"):
                    with st.spinner(f"Menganalisis keluhan {app}..."):
                        keluhan = analisis_keluhan_pujian(app, "Negatif", top_n=10)
                    if not keluhan:
                        st.info(f"Data keluhan belum tersedia untuk {app}.")
                    else:
                        for idx, item in enumerate(keluhan, 1):
                            jumlah_s = f"{item['jumlah']:,}".replace(",", ".")
                            st.markdown(
                                f'<div style="padding:0.6rem 0.8rem; margin-bottom:0.5rem; '
                                f'background:#F6F2EC; border-left:3px solid #8A6E47; border-radius:6px;">'
                                f'<div style="color:#6E5735; font-weight:700; font-size:0.9rem;">'
                                f'{idx}. "{item["frasa"]}" <span style="color:#64748B; font-weight:400; font-size:0.75rem;">({jumlah_s} ulasan)</span>'
                                f'</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            # Expander sampel
                            with st.expander(f"Lihat {len(item['sampel'])} contoh ulasan"):
                                for s in item["sampel"]:
                                    st.caption(f"• {s}")

            # Top Pujian (sentimen Positif)
            with col2:
                with kartu(f"Top Pujian — {app}"):
                    with st.spinner(f"Menganalisis pujian {app}..."):
                        pujian = analisis_keluhan_pujian(app, "Positif", top_n=10)
                    if not pujian:
                        st.info(f"Data pujian belum tersedia untuk {app}.")
                    else:
                        for idx, item in enumerate(pujian, 1):
                            jumlah_s = f"{item['jumlah']:,}".replace(",", ".")
                            st.markdown(
                                f'<div style="padding:0.6rem 0.8rem; margin-bottom:0.5rem; '
                                f'background:#EEF2F7; border-left:3px solid #24496F; border-radius:6px;">'
                                f'<div style="color:#13315C; font-weight:700; font-size:0.9rem;">'
                                f'{idx}. "{item["frasa"]}" <span style="color:#64748B; font-weight:400; font-size:0.75rem;">({jumlah_s} ulasan)</span>'
                                f'</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            with st.expander(f"Lihat {len(item['sampel'])} contoh ulasan"):
                                for s in item["sampel"]:
                                    st.caption(f"• {s}")

    # Penjelasan
    with st.expander("Bagaimana insight ini dihasilkan?"):
        st.markdown("""
Insight di halaman ini dihasilkan dengan menganalisis **frasa 2-kata (bigram)** yang paling sering muncul:

- **Top Keluhan** diambil dari ulasan yang diprediksi **Negatif** oleh model utama (SVM).
- **Top Pujian** diambil dari ulasan yang diprediksi **Positif** oleh model utama (SVM).
- Setiap frasa harus muncul minimal **10 kali** di korpus agar dianggap signifikan.
- Contoh ulasan disajikan agar pengguna dapat memverifikasi konteks keluhan/pujian secara langsung.

**Manfaat**: insight ini memberikan gambaran **isu nyata pengguna** yang dapat dijadikan bahan evaluasi dan pengembangan aplikasi.
        """)


def halaman_admin(user: dict) -> None:
    page_title("Halaman Admin", "Unggah data ulasan baru dan kelola pengguna")
    tampilkan_flash()
    # Tampilkan pesan error dari upload terakhir kalau ada
    if "last_upload_error" in st.session_state:
        st.error(st.session_state["last_upload_error"])
        if st.button("Tutup pesan error", key="tutup_err"):
            st.session_state.pop("last_upload_error", None)
            st.rerun()
    # Tombol clear cache supaya admin bisa force refresh kalau schema DB berubah
    cols_act = st.columns([3, 1])
    with cols_act[1]:
        if st.button("Bersihkan cache", use_container_width=True, help="Force refresh model + data cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            flash("success", "Cache dibersihkan.")
            st.rerun()
    data = ringkasan_global()

    with kartu("Unggah Data Ulasan Baru"):
        st.caption("Unggah ulasan mentah hasil scraping (kolom wajib: content, score, at). Sistem memproses otomatis: preprocessing, pelabelan hybrid, dan prediksi dua model. Hanya ulasan yang tanggalnya setelah data terakhir aplikasi tersebut yang dimuat, maksimal 2.000 ulasan per unggahan.")
             # ===== Template CSV Download =====
        with st.expander("Unduh Template CSV (klik di sini)", expanded=False):
            st.caption("Unduh template terlebih dahulu untuk memastikan format kolom CSV sesuai dengan yang diterima sistem.")
            import io
            template_df = pd.DataFrame({
                "content": [
                    "Contoh ulasan positif, aplikasinya bagus dan lancar",
                    "Contoh ulasan negatif, aplikasi sering force close",
                    "Aplikasi cukup bagus tapi fiturnya kurang lengkap",
                ],
                "score": [5, 1, 3],
                "at": ["2026-01-15", "2026-01-16", "2026-01-17"],
            })
            csv_buffer = io.StringIO()
            template_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="Unduh Template CSV",
                data=csv_buffer.getvalue(),
                file_name="template_unggah_ulasan.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.markdown("""
**Format kolom yang wajib ada:**
- **`content`** (teks) — isi ulasan dari pengguna
- **`score`** (angka 1–5) — rating bintang pengguna
- **`at`** (tanggal format YYYY-MM-DD) — tanggal ulasan ditulis

**Batasan:**
- Maksimal **2.000 baris** per unggahan
- File harus bertipe `.csv` atau `.xlsx`
- Semua kolom harus terisi
            """)
        st.markdown("---")   
        c1, c2 = st.columns([1, 2])
        with c1: aplikasi = st.selectbox("Aplikasi target", data["aplikasi"], key="admin_app")
        with c2: berkas = st.file_uploader("Berkas ulasan (.csv atau .xlsx)", type=["csv", "xlsx"], key="admin_file")
        if st.button("Unggah dan proses", type="primary", disabled=berkas is None):
            proses_unggahan(user, aplikasi, berkas)
            ringkasan_global.clear()
            riwayat_unggahan.clear()
            performa_semua.clear()
            metrik_model.clear()
            sentimen_tersaring.clear()
            sentimen_bulanan.clear()
            daftar_tahun.clear()
            rentang_tanggal.clear()
            analisis_keluhan_pujian.clear()
            st.rerun()

    with kartu("Riwayat Unggahan"):
        riwayat = riwayat_unggahan()
        if riwayat.empty:
            st.info("Belum ada unggahan.")
        else:
            warna_status = {"Selesai": "#24496F", "Sebagian gagal": "#5B6B7F",
                            "Dibatalkan": "#94A3B8", "Diterima": "#1D3F6E",
                            "Tanpa data baru": "#64748B"}
            # Render tabel sebagai HTML murni supaya tetap horizontal di mobile
            # (pakai overflow-x auto biar bisa di-scroll menyamping)
            def _esc(s):
                return (str(s).replace('&', '&amp;').replace('<', '&lt;')
                        .replace('>', '&gt;').replace('"', '&quot;'))

            # Gaya inline (tidak bergantung CSS global)
            TH = ("background:#F1F5F9; color:#0B2545; font-weight:700; font-size:0.72rem; "
                  "text-transform:uppercase; letter-spacing:0.3px; text-align:left; "
                  "padding:0.6rem 0.75rem; border-bottom:1px solid #E2E8F0; white-space:nowrap;")
            TD = ("padding:0.55rem 0.75rem; border-bottom:1px solid #F1F5F9; vertical-align:middle; "
                  "white-space:nowrap; overflow:hidden; text-overflow:ellipsis;")
            TDM = ("padding:0.5rem 0.4rem; border-bottom:1px solid #F1F5F9; vertical-align:top; "
                   "font-size:0.8rem; overflow:hidden; text-overflow:ellipsis;")
            THM = ("background:#F1F5F9; color:#0B2545; font-weight:700; font-size:0.66rem; "
                   "text-transform:uppercase; text-align:left; padding:0.5rem 0.4rem; "
                   "border-bottom:1px solid #E2E8F0;")

            baris_html = []
            baris_mob = []
            for idx_r, (_, r) in enumerate(riwayat.iterrows()):
                waktu_s = r["waktu"].strftime("%d %b %Y %H:%M") if pd.notna(r["waktu"]) else "-"
                waktu_m = r["waktu"].strftime("%d/%m/%y %H:%M") if pd.notna(r["waktu"]) else "-"
                jumlah = int(r['jumlah_baris']) if pd.notna(r['jumlah_baris']) else 0
                jumlah_s = f"{jumlah:,}".replace(",", ".")
                sc = warna_status.get(r["status"], "#64748B")
                berkas_full = r['berkas'] or '-'
                catatan_full = r['catatan'] or '-'
                zebra = "background:#FAFBFC;" if idx_r % 2 else ""
                baris_html.append(
                    f'<tr style="{zebra}">'
                    f'<td style="{TD}">{int(r["id"])}</td>'
                    f'<td style="{TD}">{_esc(waktu_s)}</td>'
                    f'<td style="{TD}">{_esc(r["username"])}</td>'
                    f'<td style="{TD}">{_esc(r["aplikasi"])}</td>'
                    f'<td style="{TD} font-size:0.82rem; color:#475569;" title="{_esc(berkas_full)}">{_esc(berkas_full)}</td>'
                    f'<td style="{TD} text-align:right;">{jumlah_s}</td>'
                    f'<td style="{TD} color:{sc}; font-weight:600;">{_esc(r["status"])}</td>'
                    f'<td style="{TD} font-size:0.82rem; color:#475569;" title="{_esc(catatan_full)}">{_esc(catatan_full)}</td>'
                    f'</tr>'
                )
                # Versi mobile: 4 kolom, detail (waktu, pengguna, berkas) jadi teks kecil di bawah aplikasi
                baris_mob.append(
                    f'<tr style="{zebra}">'
                    f'<td style="{TDM} color:#64748B;">#{int(r["id"])}</td>'
                    f'<td style="{TDM}"><div style="font-weight:600; color:#0F172A;">{_esc(r["aplikasi"])}</div>'
                    f'<div style="font-size:0.7rem; color:#64748B; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">'
                    f'{_esc(waktu_m)} · {_esc(r["username"])}</div>'
                    f'<div style="font-size:0.7rem; color:#94A3B8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" '
                    f'title="{_esc(berkas_full)}">{_esc(berkas_full)}</div></td>'
                    f'<td style="{TDM} text-align:right;">{jumlah_s}</td>'
                    f'<td style="{TDM} color:{sc}; font-weight:600; font-size:0.72rem; overflow:visible; word-break:break-word;">{_esc(r["status"])}</td>'
                    f'</tr>'
                )
            tabel_html = (
                '<style>'
                '.rw-mob{display:none;}'
                '@media (max-width: 768px){.rw-desk{display:none !important;} .rw-mob{display:block !important;}}'
                '</style>'
                # Desktop: tabel lengkap 8 kolom
                '<div class="rw-desk" style="overflow-x:auto; width:100%; border:1px solid #E2E8F0; '
                'border-radius:8px; background:#FFFFFF;">'
                '<table style="width:100%; min-width:1000px; border-collapse:collapse; font-size:0.88rem; '
                'color:#334155; table-layout:fixed;">'
                '<colgroup><col style="width:52px"><col style="width:150px"><col style="width:100px">'
                '<col style="width:100px"><col style="width:220px"><col style="width:80px">'
                '<col style="width:140px"><col></colgroup>'
                f'<thead><tr><th style="{TH}">ID</th><th style="{TH}">Waktu</th><th style="{TH}">Pengguna</th>'
                f'<th style="{TH}">Aplikasi</th><th style="{TH}">Berkas</th><th style="{TH} text-align:right;">Baris</th>'
                f'<th style="{TH}">Status</th><th style="{TH}">Catatan</th></tr></thead>'
                f'<tbody>{"".join(baris_html)}</tbody>'
                '</table></div>'
                # Mobile: 4 kolom, muat di layar HP
                '<div class="rw-mob" style="width:100%; border:1px solid #E2E8F0; border-radius:8px; '
                'background:#FFFFFF; overflow:hidden;">'
                '<table style="width:100%; border-collapse:collapse; color:#334155; table-layout:fixed;">'
                '<colgroup><col style="width:12%"><col style="width:45%"><col style="width:16%"><col style="width:27%"></colgroup>'
                f'<thead><tr><th style="{THM}">ID</th><th style="{THM}">Unggahan</th>'
                f'<th style="{THM} text-align:right;">Baris</th><th style="{THM}">Status</th></tr></thead>'
                f'<tbody>{"".join(baris_mob)}</tbody>'
                '</table></div>'
            )
            st.markdown(tabel_html, unsafe_allow_html=True)

            # Form pembatalan: pilih ID yang masih aktif, lalu klik tombol
            aktif = riwayat[riwayat["status"] != "Dibatalkan"].copy()
            if not aktif.empty:
                st.markdown(
                    '<div style="margin-top:1.1rem; color:#0B2545; font-weight:600; '
                    'font-size:0.9rem;">Batalkan unggahan</div>',
                    unsafe_allow_html=True,
                )
                opsi = {
                    int(row["id"]): f'#{int(row["id"])} — {row["aplikasi"]} '
                                    f'({(int(row["jumlah_baris"]) if pd.notna(row["jumlah_baris"]) else 0):,} baris, '
                                    f'{row["status"]})'
                    for _, row in aktif.iterrows()
                }
                cb1, cb2 = st.columns([3, 1])
                with cb1:
                    pilih_id = st.selectbox(
                        "ID unggahan",
                        options=list(opsi.keys()),
                        format_func=lambda i: opsi[i],
                        label_visibility="collapsed",
                        key="batal_pilih_id",
                    )
                with cb2:
                    if st.button("Batalkan", key="batal_btn_main", use_container_width=True):
                        row = aktif[aktif["id"] == pilih_id].iloc[0]
                        sukses, pesan = batalkan_unggahan(
                            int(pilih_id), row["id_awal"], row["id_akhir"],
                            jumlah_baris=row.get("jumlah_baris"),
                        )
                        if sukses:
                            flash("success", pesan)
                            riwayat_unggahan.clear()
                            ringkasan_global.clear()
                            performa_semua.clear()
                            metrik_model.clear()
                            sentimen_tersaring.clear()
                            sentimen_bulanan.clear()
                            daftar_tahun.clear()
                            rentang_tanggal.clear()
                            analisis_keluhan_pujian.clear()
                            st.rerun()
                        else:
                            st.error(pesan)

    with kartu("Kelola Pengguna"):
        pengguna = daftar_pengguna()
        if not pengguna.empty:
            tampil = pengguna.rename(columns={"id": "ID", "username": "Username", "peran": "Peran"})
            st.table(tampil)
        tab1, tab2, tab3 = st.tabs(["Tambah akun", "Ubah password / peran", "Hapus akun"])
        with tab1:
            with st.form("tambah_akun_form", clear_on_submit=True):
                u = st.text_input("Username", key="tm_u")
                p = st.text_input("Password", type="password", key="tm_p")
                r = st.selectbox("Peran", ["Pengguna", "Admin"], key="tm_r")
                submit = st.form_submit_button("Tambah", type="primary")
            if submit:
                ok, pesan = tambah_akun(u, p, r)
                if ok:
                    flash("success", pesan); daftar_pengguna.clear(); st.rerun()
                else: st.error(pesan)
        with tab2:
            if not pengguna.empty:
                pilih = st.selectbox("Pilih pengguna", pengguna["username"].tolist(), key="ub_pilih")
                with st.form("ubah_akun_form", clear_on_submit=True):
                    p_baru = st.text_input("Password baru (kosongkan jika tidak diubah)", type="password", key="ub_p")
                    r_baru = st.selectbox("Peran baru (kosongkan jika tidak diubah)", ["", "Pengguna", "Admin"], key="ub_r")
                    submit = st.form_submit_button("Ubah", type="primary")
                if submit:
                    id_user = int(pengguna[pengguna["username"] == pilih]["id"].iloc[0])
                    ok, pesan = ubah_akun(id_user, p_baru, r_baru)
                    if ok:
                        flash("success", pesan); daftar_pengguna.clear(); st.rerun()
                    else: st.error(pesan)
        with tab3:
            if not pengguna.empty:
                lain = pengguna[pengguna["username"] != user["username"]]["username"].tolist()
                if lain:
                    pilih = st.selectbox("Pilih pengguna yang akan dihapus", lain, key="hp_pilih")
                    if st.button("Hapus akun", type="primary", key="hp_btn"):
                        id_user = int(pengguna[pengguna["username"] == pilih]["id"].iloc[0])
                        ok, pesan = hapus_akun(id_user)
                        if ok:
                            flash("success", pesan); daftar_pengguna.clear(); st.rerun()
                        else: st.error(pesan)
                else:
                    st.info("Tidak ada pengguna lain untuk dihapus.")


# ---------------------------------------------------------------------------
# Pipeline: preprocessing, pelabelan hybrid, pelatihan model, prediksi
# ---------------------------------------------------------------------------
NEGASI = {"tidak", "bukan", "jangan", "belum", "tak", "nggak", "gak", "ga", "tdk", "jgn"}


@st.cache_resource(show_spinner=False)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@st.cache_resource(show_spinner=False)
def _stopwords():
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    sw = set(StopWordRemoverFactory().get_stop_words())
    sw -= NEGASI  # negasi dipertahankan untuk valence tuning
    return sw


@st.cache_resource(show_spinner=False)
def _leksikon():
    pos, neg = {}, {}
    for path in ("data/inset_positive.tsv", "inset_positive.tsv"):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                next(f, None)
                for ln in f:
                    parts = ln.strip().split("\t")
                    if len(parts) == 2:
                        try: pos[parts[0].lower()] = int(parts[1])
                        except ValueError: pass
            break
    for path in ("data/inset_negative.tsv", "inset_negative.tsv"):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                next(f, None)
                for ln in f:
                    parts = ln.strip().split("\t")
                    if len(parts) == 2:
                        try: neg[parts[0].lower()] = int(parts[1])
                        except ValueError: pass
            break
    return pos, neg


def preprocess_teks(teks: str) -> str:
    """Case folding, hapus URL/mention/hashtag/angka/tanda baca, tokenisasi, stopword, stemming."""
    if not isinstance(teks, str): return ""
    t = teks.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+|#\w+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    stops = _stopwords()
    stemmer = _stemmer()
    tokens = []
    for w in t.split():
        if len(w) < 3: continue
        if w in stops: continue
        tokens.append(stemmer.stem(w))
    return " ".join(tokens)


def label_hybrid(teks_bersih: str, rating, pos_lex: dict, neg_lex: dict) -> tuple:
    """Return (label, kategori_sumber) dengan Hybrid: InSet + rating + valence tuning.
    Netral SELALU di-redistribute ke Positif / Negatif berdasarkan skor leksikon,
    rating, atau default majority class (sesuai metode skripsi).
    """
    tokens = teks_bersih.split()
    skor = 0
    ada_kata_leksikon = False
    i = 0
    while i < len(tokens):
        w = tokens[i]
        negasi = (w in NEGASI) and (i + 1 < len(tokens))
        target = tokens[i + 1] if negasi else w
        if target in pos_lex:
            skor += (-pos_lex[target]) if negasi else pos_lex[target]
            ada_kata_leksikon = True
        elif target in neg_lex:
            skor += (-neg_lex[target]) if negasi else neg_lex[target]
            ada_kata_leksikon = True
        i += 2 if negasi else 1

    try: rating = int(rating)
    except Exception: rating = 0

    # 1. Leksikon + rating kongruen
    if ada_kata_leksikon:
        if skor > 0 and rating >= 3: return "Positif", "leksikon"
        if skor < 0 and rating <= 3: return "Negatif", "leksikon"
        # 2. Konflik → ikut rating ekstrim
        if rating >= 4: return "Positif", "rating"
        if rating <= 2: return "Negatif", "rating"
        # 3. rating = 3 dengan leksikon → redistribute ke arah skor
        if skor > 0: return "Positif", "netral → dekat positif (kata sentimen)"
        if skor < 0: return "Negatif", "netral → dekat negatif (kata sentimen)"
        # 4. rating = 3, skor = 0 (kata-kata leksikon saling cancel) → model bantu
        return "Negatif", "netral → model bantu (Complement NB)"
    # Tidak ada kata leksikon
    if rating >= 4: return "Positif", "rating"
    if rating <= 2: return "Negatif", "rating"
    # rating = 3, tidak ada info sentimen → default ke majority class (Negatif)
    return "Negatif", "netral → model bantu (Complement NB)"


def _cari_tabel_ulasan() -> tuple:
    """Return (nama_tabel, kolom_teks) kalau ada tabel ulasan dengan kolom teks; else (None, None)."""
    try:
        df = kueri(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position"
        )
    except Exception:
        return None, None
    if df.empty: return None, None
    tabel_kolom = df.groupby("table_name")["column_name"].apply(list).to_dict()
    kandidat_tabel = ("ulasan", "ulasan_mentah", "review", "reviews", "content", "comment", "comments")
    kandidat_kolom = ("content_bersih", "content_final", "content", "ulasan", "teks", "text", "review", "komentar")
    for tabel in kandidat_tabel:
        if tabel in tabel_kolom:
            kolom = tabel_kolom[tabel]
            for kol in kandidat_kolom:
                if kol in kolom:
                    return tabel, kol
    return None, None


def _pastikan_tabel_ulasan() -> tuple:
    """Pastikan ada tabel ulasan. Kalau belum ada, buat otomatis dengan skema minimal.
    Return (nama_tabel, kolom_teks)."""
    nama, kolom = _cari_tabel_ulasan()
    if nama is not None: return nama, kolom
    # Coba buat tabel ulasan minimal
    try:
        eksekusi(
            """CREATE TABLE IF NOT EXISTS ulasan (
                 id_ulasan SERIAL PRIMARY KEY,
                 content TEXT,
                 score INT,
                 at_date DATE,
                 content_bersih TEXT
               )"""
        )
        return "ulasan", "content"
    except Exception:
        return None, None


@st.cache_resource(show_spinner="Melatih model pada data yang ada (sekali per sesi)...")
def latih_model_per_aplikasi(nama_aplikasi: str, cache_key: str = ""):
    """Latih TF-IDF + ComplementNB + LinearSVC dari data pelabelan yang sudah ada di DB.
    cache_key bisa diubah untuk invalidate cache saat schema berubah.
    Return (vec, nb, svm). Kalau tabel ulasan tidak tersedia, return (None, None, None).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import ComplementNB
    from sklearn.svm import LinearSVC

    nama_tabel, kolom_teks = _cari_tabel_ulasan()
    if nama_tabel is None:
        return None, None, None

    idm = model_utama_id()
    sql = f"""
        SELECT u.{kolom_teks} AS teks, s.label_sentimen AS label
        FROM fact_sentimen f
        JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi
        JOIN dim_sentimen s ON s.id_sentimen = f.id_sentimen
        JOIN {nama_tabel} u ON u.id_ulasan = f.id_ulasan
        WHERE a.nama_aplikasi = %s AND f.id_model = %s
          AND s.label_sentimen IN ('Positif','Negatif')
          AND u.{kolom_teks} IS NOT NULL AND LENGTH(u.{kolom_teks}) > 0
        LIMIT 15000
    """
    try:
        df = kueri(sql, (nama_aplikasi, idm))
    except Exception:
        return None, None, None
    if df.empty or len(df) < 100:
        return None, None, None
    X = df["teks"].astype(str).tolist()
    y = df["label"].str.strip().str.title().tolist()
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, lowercase=True)
    Xv = vec.fit_transform(X)
    nb = ComplementNB().fit(Xv, y)
    svm = LinearSVC(C=1.0, max_iter=2000).fit(Xv, y)
    return vec, nb, svm


def id_sentimen_map() -> dict:
    df = kueri("SELECT id_sentimen, label_sentimen FROM dim_sentimen")
    return {r["label_sentimen"].strip().title(): int(r["id_sentimen"]) for _, r in df.iterrows()}


def id_model_map() -> dict:
    df = kueri("SELECT id_model, nama_model FROM dim_model")
    return {r["nama_model"]: int(r["id_model"]) for _, r in df.iterrows()}


def id_aplikasi_dari_nama(nama: str) -> int:
    df = kueri("SELECT id_aplikasi FROM dim_aplikasi WHERE nama_aplikasi = %s LIMIT 1", (nama,))
    return int(df.iloc[0]["id_aplikasi"]) if not df.empty else None


def _max_id(tabel: str, kolom: str) -> int:
    """Ambil MAX(kolom) dari tabel, atau 0 kalau kosong/tabel tidak ada."""
    try:
        df = kueri(f"SELECT COALESCE(MAX({kolom}), 0) AS mx FROM {tabel}")
        return int(df.iloc[0]["mx"])
    except Exception:
        return 0


def ambil_atau_buat_id_waktu(tgl) -> int:
    df = kueri("SELECT id_waktu FROM dim_waktu WHERE tanggal = %s LIMIT 1", (tgl,))
    if not df.empty: return int(df.iloc[0]["id_waktu"])
    # Pakai MAX+1 supaya tidak bentrok dengan sequence yang mungkin out-of-sync
    new_id = _max_id("dim_waktu", "id_waktu") + 1
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO dim_waktu (id_waktu, tanggal, bulan, tahun) VALUES (%s, %s, %s, %s)",
            (new_id, tgl, tgl.month, tgl.year),
        )
    conn.commit()
    return new_id


def proses_unggahan(user: dict, aplikasi: str, berkas) -> None:
    # 1. Baca berkas
    try:
        if berkas.name.lower().endswith(".csv"):
            df = pd.read_csv(berkas)
        else:
            df = pd.read_excel(berkas)
    except Exception as exc:
        flash("error", f"Berkas tidak dapat dibaca: {exc}"); return

    # Normalisasi nama kolom
    df.columns = [c.lower().strip() for c in df.columns]
    hilang = {"content", "score", "at"} - set(df.columns)
    if hilang:
        flash("error", f"Kolom wajib tidak lengkap: {', '.join(sorted(hilang))}."); return

    n_awal = len(df)
    df = df[["content", "score", "at"]].copy()
    df["at"] = pd.to_datetime(df["at"], errors="coerce").dt.date
    df["content"] = df["content"].astype(str).str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)

    # 2. Buang kosong
    n_kosong = int((df["content"].str.len() == 0).sum() + df["at"].isna().sum())
    df = df[(df["content"].str.len() > 0) & df["at"].notna()]

    # 3. Filter hanya ulasan lebih baru dari tanggal terakhir aplikasi ini
    try:
        idm = model_utama_id()
        df_tgl = kueri(
            "SELECT MAX(w.tanggal) AS mx FROM fact_sentimen f JOIN dim_waktu w ON w.id_waktu = f.id_waktu "
            "JOIN dim_aplikasi a ON a.id_aplikasi = f.id_aplikasi WHERE f.id_model = %s AND a.nama_aplikasi = %s",
            (idm, aplikasi),
        )
        tgl_terakhir = df_tgl.iloc[0]["mx"]
    except Exception:
        tgl_terakhir = None
    if tgl_terakhir is not None:
        df = df[df["at"] > tgl_terakhir]
    n_baru = len(df)

    if n_baru == 0:
        flash("info", f"Tidak ada ulasan baru. {n_awal} ulasan dilewati (periodenya sudah tercakup sampai {tgl_terakhir}).")
        try:
            eksekusi(
                "INSERT INTO riwayat_pelatihan (waktu, id_user, aplikasi, berkas, jumlah_baris, status, catatan) "
                "VALUES (NOW(), %s, %s, %s, %s, 'Tanpa data baru', %s)",
                (user["id_user"], aplikasi, berkas.name, 0,
                 f"{n_awal} ulasan sampai {tgl_terakhir} sudah ada."),
            )
        except Exception: pass
        return

    if n_baru > 2000:
        flash("error", f"Jumlah baris baru ({n_baru}) melebihi batas 2.000 per unggahan."); return

    # 4. Preprocessing
    prog = st.progress(0.0, text="Preprocessing teks...")
    hasil_bersih = []
    for idx, teks in enumerate(df["content"].tolist()):
        hasil_bersih.append(preprocess_teks(teks))
        if idx % 50 == 0:
            prog.progress(min(0.3, 0.3 * idx / max(1, n_baru)), text=f"Preprocessing {idx}/{n_baru}...")
    df["content_bersih"] = hasil_bersih

    # 5. Pelabelan Hybrid
    prog.progress(0.35, text="Pelabelan hybrid (InSet + rating + valence)...")
    pos_lex, neg_lex = _leksikon()
    if not pos_lex or not neg_lex:
        flash("error", "File leksikon InSet tidak ditemukan. Pastikan folder 'data/' berisi inset_positive.tsv dan inset_negative.tsv di repo."); return
    labels, sumber_label = [], []
    for teks_b, rating in zip(df["content_bersih"], df["score"]):
        lab, src = label_hybrid(teks_b, rating, pos_lex, neg_lex)
        labels.append(lab); sumber_label.append(src)
    df["label"] = labels
    df["sumber_label"] = sumber_label

    n_leksikon = int(sum(1 for s in sumber_label if s == "leksikon"))
    n_rating = int(sum(1 for s in sumber_label if s == "rating"))
    n_netral_kata = int(sum(1 for s in sumber_label if "dekat" in s))
    n_netral_model = int(sum(1 for s in sumber_label if "model bantu" in s))
    n_positif = int(sum(1 for l in labels if l == "Positif"))
    n_negatif = int(sum(1 for l in labels if l == "Negatif"))
    n_netral = 0  # Netral sekarang selalu di-redistribute, tidak ada yang tersisa

    # 6. Prediksi NB + SVM — semua ulasan dipakai (Netral sudah di-redistribute ke Positif/Negatif)
    df_terpakai = df[df["label"].isin(["Positif", "Negatif"])].reset_index(drop=True)
    n_dipakai = len(df_terpakai)
    if n_dipakai == 0:
        flash("warning", "Tidak ada ulasan yang bisa diproses.")
        return

    prog.progress(0.5, text=f"Melatih / memuat model untuk {aplikasi}...")
    # Deteksi tabel ulasan dulu (juga dipakai untuk insert nanti)
    nama_tabel_ulasan, kolom_teks_ulasan = _pastikan_tabel_ulasan()
    if nama_tabel_ulasan is None:
        flash("error", "Tidak bisa menemukan atau membuat tabel 'ulasan' di database.")
        return
    # Cache key berdasar schema aktual supaya auto-invalidate jika tabel berubah
    cache_key = f"{nama_tabel_ulasan}:{kolom_teks_ulasan}"
    vec, nb, svm = latih_model_per_aplikasi(aplikasi, cache_key)
    if vec is None:
        # Fallback: tabel ulasan tidak tersedia atau data latih kurang.
        # Pakai label hybrid sebagai prediksi dua model (artinya prediksi == label).
        flash("info", "Model tidak dapat dilatih ulang (tabel teks ulasan tidak ditemukan). "
                "Ulasan baru dimasukkan dengan label hybrid dipakai sebagai prediksi NB dan SVM.")
        pred_nb = df_terpakai["label"].tolist()
        pred_svm = df_terpakai["label"].tolist()
    else:
        Xv = vec.transform(df_terpakai["content"].tolist())
        pred_nb = nb.predict(Xv)
        pred_svm = svm.predict(Xv)

    # 7. Insert ke DB
    prog.progress(0.75, text="Menyimpan ke basis data...")
    id_app = id_aplikasi_dari_nama(aplikasi)
    sent_map = id_sentimen_map()
    model_map = id_model_map()
    id_nb = next((v for k, v in model_map.items() if "complement" in k.lower() or ("naive" in k.lower() and "bayes" in k.lower())), None)
    id_svm = next((v for k, v in model_map.items() if "svm" in k.lower()), None)
    if id_nb is None or id_svm is None:
        flash("error", f"Model NB atau SVM tidak ditemukan di dim_model. Daftar: {list(model_map.keys())}"); return

    # Cache id_waktu per tanggal
    cache_waktu = {}
    def waktu_id(tgl):
        if tgl not in cache_waktu: cache_waktu[tgl] = ambil_atau_buat_id_waktu(tgl)
        return cache_waktu[tgl]

    # nama_tabel_ulasan & kolom_teks_ulasan sudah di-deteksi di langkah training di atas
    # Cek kolom fact_sentimen yang tersedia
    try:
        df_kol_fakta = kueri(
            "SELECT column_name, is_nullable FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name='fact_sentimen'"
        )
        kol_fakta = set(df_kol_fakta["column_name"].tolist())
        kol_nullable = dict(zip(df_kol_fakta["column_name"], df_kol_fakta["is_nullable"]))
    except Exception:
        kol_fakta = {"id_aplikasi","id_waktu","id_model","id_sentimen","id_sentimen_prediksi","id_ulasan"}
        kol_nullable = {}

    pakai_prediksi_benar = "prediksi_benar" in kol_fakta
    pakai_data_uji = "data_uji" in kol_fakta
    pakai_id_ulasan = "id_ulasan" in kol_fakta

    # Cek kolom tabel ulasan yang tersedia (untuk INSERT yang kompatibel)
    try:
        df_kol_ulasan = kueri(
            f"SELECT column_name FROM information_schema.columns "
            f"WHERE table_schema='public' AND table_name='{nama_tabel_ulasan}'"
        )
        kol_ulasan = set(df_kol_ulasan["column_name"].tolist())
    except Exception:
        kol_ulasan = {kolom_teks_ulasan, "id_ulasan"}

    # Hitung next_id DARI KEDUA tabel supaya tidak konflik dengan id_ulasan di fact_sentimen asli
    # (kalau pipeline lama tidak pakai tabel ulasan, id_ulasan di fact bisa 1..N tanpa ada di tabel ulasan)
    max_ulasan = _max_id(nama_tabel_ulasan, "id_ulasan")
    max_fact_u = _max_id("fact_sentimen", "id_ulasan")
    next_id_ulasan = max(max_ulasan, max_fact_u) + 1
    id_ulasan_awal = next_id_ulasan  # untuk rollback nanti
    kol_pk_fakta = None
    for kandidat in ("id_fact", "id_fakta", "id_fact_sentimen"):
        if kandidat in kol_fakta:
            kol_pk_fakta = kandidat; break
    next_id_fakta = (_max_id("fact_sentimen", kol_pk_fakta) + 1) if kol_pk_fakta else None

    # Tambah kolom id_ulasan_awal dan id_ulasan_akhir di riwayat_pelatihan kalau belum ada
    try:
        eksekusi("ALTER TABLE riwayat_pelatihan ADD COLUMN IF NOT EXISTS id_ulasan_awal INT")
        eksekusi("ALTER TABLE riwayat_pelatihan ADD COLUMN IF NOT EXISTS id_ulasan_akhir INT")
    except Exception: pass

    # Insert secara batch (sekali kirim ke database) supaya cepat.
    # Sebelumnya tiap ulasan dikirim satu per satu + commit, sehingga 500 ulasan = ±2.000 kali bolak-balik ke Neon.
    from psycopg2.extras import execute_values

    gagal = 0
    pesan_error_pertama = None

    # Kolom tabel ulasan (sama untuk semua baris)
    kol_u = ["id_ulasan", kolom_teks_ulasan]
    if "score" in kol_ulasan: kol_u.append("score")
    if "at_date" in kol_ulasan: kol_u.append("at_date")
    elif "tanggal" in kol_ulasan: kol_u.append("tanggal")
    if "content_bersih" in kol_ulasan and kolom_teks_ulasan != "content_bersih":
        kol_u.append("content_bersih")

    # Kolom tabel fakta (sama untuk semua baris)
    kol_f = ([kol_pk_fakta] if kol_pk_fakta else []) + [
        "id_ulasan", "id_aplikasi", "id_waktu", "id_model", "id_sentimen", "id_sentimen_prediksi"]
    if pakai_prediksi_benar: kol_f.append("prediksi_benar")
    if pakai_data_uji: kol_f.append("data_uji")
    kol_f = [k for k in kol_f if k in kol_fakta]

    prog.progress(0.8, text="Menyiapkan data untuk disimpan...")
    baris_u, baris_f = [], []
    id_u = next_id_ulasan
    id_f = next_id_fakta
    for i, row in df_terpakai.iterrows():
        id_label = sent_map.get(row["label"])
        id_pred_nb = sent_map.get(str(pred_nb[i]))
        id_pred_svm = sent_map.get(str(pred_svm[i]))
        id_w = waktu_id(row["at"])

        nilai_u = {"id_ulasan": id_u, kolom_teks_ulasan: row["content"], "score": int(row["score"]),
                   "at_date": row["at"], "tanggal": row["at"], "content_bersih": row["content_bersih"]}
        baris_u.append(tuple(nilai_u[k] for k in kol_u))

        for id_mod_cur, id_pred_cur in [(id_nb, id_pred_nb), (id_svm, id_pred_svm)]:
            nilai_f = {"id_ulasan": id_u, "id_aplikasi": id_app, "id_waktu": id_w, "id_model": id_mod_cur,
                       "id_sentimen": id_label, "id_sentimen_prediksi": id_pred_cur,
                       "prediksi_benar": id_label == id_pred_cur, "data_uji": False}
            if kol_pk_fakta:
                nilai_f[kol_pk_fakta] = id_f
                id_f += 1
            baris_f.append(tuple(nilai_f[k] for k in kol_f))
        id_u += 1

    prog.progress(0.9, text=f"Menyimpan {len(baris_u)} ulasan ke basis data...")
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            execute_values(cur, f"INSERT INTO {nama_tabel_ulasan} ({', '.join(kol_u)}) VALUES %s",
                           baris_u, page_size=1000)
            execute_values(cur, f"INSERT INTO fact_sentimen ({', '.join(kol_f)}) VALUES %s",
                           baris_f, page_size=1000)
        conn.commit()
        next_id_ulasan = id_u
    except Exception as e:
        # Semua dibatalkan supaya database tidak setengah terisi
        try: conn.rollback()
        except Exception: pass
        gagal = n_dipakai
        pesan_error_pertama = str(e)

    # Simpan pesan error ke session_state supaya tetap terlihat setelah rerun
    if gagal > 0 and pesan_error_pertama:
        st.session_state["last_upload_error"] = (
            f"Ada {gagal} baris gagal insert. Pesan error pertama dari PostgreSQL:\n\n{pesan_error_pertama}"
        )
    else:
        st.session_state.pop("last_upload_error", None)

    # 8. Catat ke riwayat_pelatihan + unggahan
    id_ulasan_akhir = next_id_ulasan - 1  # id terakhir yang berhasil di-insert (atau coba)
    catatan_lengkap = (
        f"Diproses: {n_dipakai} dipakai ({n_positif} positif / {n_negatif} negatif); "
        f"{n_netral_kata} netral→dekat kata sentimen; {n_netral_model} netral→model bantu; "
        f"{gagal} gagal insert."
    )
    if gagal > 0 and pesan_error_pertama:
        catatan_lengkap += f" Error: {pesan_error_pertama[:300]}"
    status_akhir = ("Gagal" if gagal >= n_dipakai else "Sebagian gagal") if gagal > 0 else "Selesai"
    try:
        eksekusi(
            "INSERT INTO riwayat_pelatihan (waktu, id_user, aplikasi, berkas, jumlah_baris, status, catatan, id_ulasan_awal, id_ulasan_akhir) "
            "VALUES (NOW(), %s, %s, %s, %s, %s, %s, %s, %s)",
            (user["id_user"], aplikasi, berkas.name, n_dipakai, status_akhir, catatan_lengkap,
             id_ulasan_awal if n_dipakai - gagal > 0 else None,
             id_ulasan_akhir if n_dipakai - gagal > 0 else None),
        )
    except Exception: pass
    try:
        df_riw = kueri("SELECT id FROM riwayat_pelatihan ORDER BY id DESC LIMIT 1")
        id_riw = int(df_riw.iloc[0]["id"]) if not df_riw.empty else None
        if id_riw is not None:
            eksekusi(
                """INSERT INTO unggahan (id_riwayat, id_aplikasi, n_awal, n_kosong, n_dipakai, n_leksikon, n_rating, n_netral_kata, n_netral_model, n_positif, n_negatif, dibatalkan)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, FALSE)""",
                (id_riw, id_app, n_awal, n_kosong, n_dipakai, n_leksikon, n_rating, n_netral_kata, n_netral_model, n_positif, n_negatif),
            )
    except Exception: pass

    prog.progress(1.0, text="Selesai.")
    flash("success", 
        f"Berhasil memproses {n_dipakai} ulasan untuk {aplikasi}: "
        f"{n_positif} positif, {n_negatif} negatif. "
        f"({n_netral_kata + n_netral_model} netral di-redistribute). "
        f"({gagal} gagal insert jika ada.)"
    )
    # Bersihkan cache supaya dashboard refresh
    ringkasan_global.clear()
    performa_semua.clear()
    metrik_model.clear()
    sentimen_tersaring.clear()
    sentimen_bulanan.clear()
    daftar_tahun.clear()
    rentang_tanggal.clear()
    analisis_keluhan_pujian.clear()


# ---------------------------------------------------------------------------
# Login modern
# ---------------------------------------------------------------------------
def halaman_login() -> None:
    col_kiri, col_tengah, col_kanan = st.columns([0.5, 2, 0.5])
    with col_tengah:
        st.markdown(
            '<div style="text-align:center; padding:1rem 0 1.2rem 0;">'
            '<div style="display:inline-flex; align-items:center; justify-content:center; '
            'width:56px; height:56px; border-radius:14px; '
            'background:linear-gradient(135deg, #1E5A8A 0%, #0A3B5E 100%); '
            'color:white; font-size:1.8rem; margin-bottom:0.8rem; '
            'box-shadow:0 8px 20px rgba(30,90,138,0.25);">📊</div>'
            '<div style="color:#0A3B5E; font-size:1.55rem; font-weight:800; '
            'margin:0 0 0.4rem 0; letter-spacing:-0.02em;">Analisis Sentimen</div>'
            '<div style="color:#64748B; font-size:0.92rem;">Instagram, TikTok, dan X · Google Play Store</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        tab_masuk, tab_daftar = st.tabs(["Masuk", "Daftar"])
        with tab_masuk:
            with st.form("form_masuk", clear_on_submit=False):
                u = st.text_input("Username", key="masuk_u", placeholder="masukkan username")
                p = st.text_input("Password", type="password", key="masuk_p", placeholder="masukkan password")
                submit = st.form_submit_button("Masuk", use_container_width=True, type="primary")
            if submit:
                if not u or not p:
                    st.error("Username dan password wajib diisi.")
                else:
                    user = masuk(u, p)
                    if user is None:
                        st.error("Username atau password salah.")
                    else:
                        st.session_state["user"] = user
                        st.rerun()
        with tab_daftar:
            with st.form("form_daftar", clear_on_submit=True):
                u = st.text_input("Username baru", key="daftar_u", placeholder="pilih username unik")
                p = st.text_input("Password", type="password", key="daftar_p", placeholder="minimal 6 karakter")
                k = st.text_input("Konfirmasi password", type="password", key="daftar_k", placeholder="ulangi password")
                submit = st.form_submit_button("Daftar", use_container_width=True, type="primary")
            if submit:
                ok, pesan = daftar(u, p, k)
                if ok: st.success(pesan)
                else: st.error(pesan)
            st.caption("Akun baru otomatis berperan Pengguna.")


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def aplikasi_utama() -> None:
    user = st.session_state["user"]
    opsi = ["Ringkasan", "Perbandingan Sentimen", "Performa Algoritma", "Top Keluhan & Pujian"]
    if user["role"] == "Admin":
        opsi.append("Admin")

    with st.sidebar:
        st.markdown(
            '<div style="padding:0.2rem 0.4rem 1rem 0.4rem; border-bottom:1px solid rgba(255,255,255,0.15); margin-bottom:0.9rem;">'
            '<div style="font-size:1.15rem; font-weight:800; color:#FFFFFF; letter-spacing:0.01em;">Analisis Sentimen</div>'
            '<div style="font-size:0.78rem; color:#AFC0D3;">Instagram · TikTok · X</div></div>',
            unsafe_allow_html=True,
        )
        inisial = (user["username"][:2] or "?").upper()
        st.markdown(
            f'<div style="display:flex; align-items:center; gap:0.6rem; background:rgba(255,255,255,0.08); '
            f'border-radius:6px; padding:0.6rem 0.7rem; margin-bottom:1rem;">'
            f'<div style="width:34px; height:34px; border-radius:50%; background:#8FA3BA; color:#0B2545; '
            f'display:flex; align-items:center; justify-content:center; font-weight:800; font-size:0.85rem;">{inisial}</div>'
            f'<div><div style="color:#FFFFFF; font-weight:700; font-size:0.9rem;">{user["username"]}</div>'
            f'<div style="color:#AFC0D3; font-size:0.75rem;">{user["role"]}</div></div></div>'
            '<div style="color:#8FA3BA; font-size:0.7rem; font-weight:700; letter-spacing:0.1em; '
            'text-transform:uppercase; padding:0 0.4rem 0.3rem 0.4rem;">Menu</div>',
            unsafe_allow_html=True,
        )
        aktif = st.session_state.get("halaman_aktif", "Ringkasan")
        if aktif not in opsi: aktif = "Ringkasan"
        pilihan = st.radio("Menu", opsi, index=opsi.index(aktif), key="nav_radio", label_visibility="collapsed")
        if pilihan != aktif:
            st.session_state["halaman_aktif"] = pilihan
            st.rerun()
        st.markdown("<div style='height:1.5rem; border-bottom:1px solid rgba(255,255,255,0.15); margin-bottom:1rem;'></div>",
                    unsafe_allow_html=True)
        if st.button("Keluar", use_container_width=True):
            st.session_state.pop("user", None)
            st.rerun()

    if pilihan == "Ringkasan": halaman_ringkasan()
    elif pilihan == "Perbandingan Sentimen": halaman_sentimen()
    elif pilihan == "Performa Algoritma": halaman_performa()
    elif pilihan == "Top Keluhan & Pujian": halaman_evaluasi()
    elif pilihan == "Admin": halaman_admin(user)

    st.markdown(
        '<div class="app-footer"><span>Dashboard Analisis Sentimen Ulasan Aplikasi Media Sosial</span>'
        '<span>Sumber data: ulasan Google Play Store · Model: Naive Bayes &amp; SVM</span></div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    if "user" not in st.session_state: halaman_login()
    else: aplikasi_utama()


if __name__ == "__main__":
    main()

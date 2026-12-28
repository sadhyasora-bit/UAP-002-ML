import base64
import io
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import streamlit as st
from xgboost import XGBClassifier

# ------------------------------------------------------------------
# Direktori & Helper Gambar Lokal (Base64)
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DEFAULT_CSV_PATH = os.path.join(DATA_DIR, "student_performance_75k.csv")


def get_image_data_uri(filename):
    """Mengubah file gambar lokal di folder assets/ menjadi data URI base64."""
    path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(path):
        return ""
    ext = os.path.splitext(filename)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".avif": "image/avif",
        ".webp": "image/webp",
    }
    mime = mime_map.get(ext, "image/png")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


BG_SIDEBAR_URI = get_image_data_uri("latar-biru.jpg")
BG_MAIN_URI = get_image_data_uri("latar ibs.avif")
DOSEN_URI = get_image_data_uri("dosen ibs.jpg")
LOGO_URI = get_image_data_uri("logo IBS.png")

# ------------------------------------------------------------------
# Konfigurasi Halaman & Palet Warna (Navy + Amber)
# ------------------------------------------------------------------
NAVY = "#0E2F4C"
NAVY_LIGHT = "#1B466C"
AMBER = "#F59E0B"
AMBER_DARK = "#D97706"
BG_COLOR = "#EFF2F5"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#64748B"

st.set_page_config(
    page_title="Dashboard Prediksi — Institut Buatan Safwa",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom CSS (Tanpa Bilah Putih Atas, Latar Gedung Full)
# ------------------------------------------------------------------
main_bg_css = (
    f"""
    background-image: linear-gradient(rgba(255, 255, 255, 0.86), rgba(255, 255, 255, 0.90)), url("{BG_MAIN_URI}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    """
    if BG_MAIN_URI
    else f"background-color: {BG_COLOR};"
)

sidebar_bg_css = (
    f"""
    background-image: url("{BG_SIDEBAR_URI}");
    background-size: cover;
    background-position: center;
    """
    if BG_SIDEBAR_URI
    else f"background: linear-gradient(180deg, #02081f 0%, #0a1f6e 50%, #02081f 100%);"
)

st.markdown(
    f"""
    <style>
    /* Hapus bilah putih / header bawaan Streamlit di bagian paling atas */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    #MainMenu,
    footer {{
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }}

    .stApp {{
        {main_bg_css}
        color: {TEXT_DARK};
    }}
    .block-container {{
        padding-top: 1.8rem !important;
        padding-bottom: 2rem;
    }}

    /* Sidebar dengan Latar Gradien Biru */
    [data-testid="stSidebar"] {{
        {sidebar_bg_css}
        color: #F8FAFC;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] .stMarkdown {{
        color: #F8FAFC !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255,255,255,0.20);
    }}

    /* Fix teks & panah gelap di dalam dropdown sidebar */
    [data-testid="stSidebar"] div[data-baseweb="select"] > div {{
        background-color: #FFFFFF !important;
        border: 1px solid rgba(255,255,255,0.35) !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="select"] *,
    [data-testid="stSidebar"] div[data-baseweb="select"] span,
    [data-testid="stSidebar"] div[data-baseweb="select"] div,
    [data-testid="stSidebar"] div[data-baseweb="select"] input {{
        color: {TEXT_DARK} !important;
        -webkit-text-fill-color: {TEXT_DARK} !important;
    }}
    [data-testid="stSidebar"] div[data-baseweb="select"] svg,
    [data-testid="stSidebar"] div[data-baseweb="select"] svg path {{
        fill: {TEXT_DARK} !important;
        color: {TEXT_DARK} !important;
    }}
    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] div[role="option"] {{
        color: {TEXT_DARK} !important;
    }}

    /* Radio navigasi sidebar */
    [data-testid="stSidebar"] .stRadio > div {{
        gap: 0.3rem;
    }}
    [data-testid="stSidebar"] .stRadio label {{
        padding: 0.5rem 0.7rem;
        border-radius: 6px;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }}
    [data-testid="stSidebar"] .stRadio label:hover {{
        background-color: rgba(255,255,255,0.14);
    }}

    /* Profil Dosen di Sidebar */
    .profile-box {{
        text-align: center;
        padding: 0.5rem 0 0.75rem 0;
    }}
    .profile-photo {{
        width: 88px;
        height: 88px;
        border-radius: 50%;
        object-fit: cover;
        border: 3px solid {AMBER};
        margin: 0 auto 0.65rem auto;
        display: block;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
    }}
    .profile-avatar {{
        width: 84px;
        height: 84px;
        border-radius: 50%;
        background: rgba(255,255,255,0.14);
        border: 3px solid {AMBER};
        margin: 0 auto 0.65rem auto;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 1.5rem;
        color: #FFFFFF;
    }}
    .profile-name {{
        font-size: 0.96rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.3;
    }}
    .profile-role {{
        font-size: 0.75rem;
        color: rgba(255,255,255,0.78);
        margin-top: 0.25rem;
        line-height: 1.35;
    }}

    /* Header Logo Kampus Pojok Kanan */
    .campus-logo-box {{
        display: flex;
        align-items: center;
        justify-content: flex-end;
        gap: 0.6rem;
        padding-top: 0.2rem;
    }}
    .campus-logo-box img {{
        width: 58px;
        height: 58px;
        object-fit: contain;
        border-radius: 50%;
        background: rgba(255,255,255,0.92);
        padding: 3px;
        box-shadow: 0 2px 8px rgba(14, 47, 76, 0.12);
    }}
    .campus-logo-text {{
        font-size: 0.85rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.25;
        text-align: left;
    }}

    /* Kartu KPI */
    .kpi-card {{
        background: rgba(255, 255, 255, 0.95);
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 10px rgba(14, 47, 76, 0.06);
        border: 1px solid #E2E8F0;
        height: 100%;
    }}
    .kpi-card-dark {{
        background: {NAVY};
        color: #FFFFFF;
        border-radius: 10px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 4px 14px rgba(14, 47, 76, 0.18);
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        margin-bottom: 0.4rem;
    }}
    .kpi-card-dark .kpi-label {{
        color: rgba(255,255,255,0.75);
    }}
    .kpi-value {{
        font-size: 1.75rem;
        font-weight: 700;
        color: {NAVY};
        line-height: 1.15;
    }}
    .kpi-card-dark .kpi-value {{
        color: #FFFFFF;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {TEXT_MUTED};
        margin-top: 0.35rem;
    }}
    .kpi-card-dark .kpi-sub {{
        color: {AMBER};
        font-weight: 600;
    }}

    /* Container putih agar kontras di atas latar gedung */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: rgba(255, 255, 255, 0.93);
        border-radius: 10px;
    }}

    /* Judul Panel */
    .panel-title {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {NAVY};
        margin-bottom: 0.65rem;
    }}

    /* Badge Status */
    .badge-pass {{
        display: inline-block;
        background: #E6F4EA;
        color: #155724;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }}
    .badge-risk {{
        display: inline-block;
        background: #FEF3C7;
        color: #92400E;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }}

    /* Tombol Utama Amber */
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {{
        background-color: {AMBER};
        color: {NAVY};
        border: none;
        font-weight: 700;
        border-radius: 6px;
    }}
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {{
        background-color: {AMBER_DARK};
        color: #FFFFFF;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------
# Load Artefak Model
# ------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    rf = joblib.load(os.path.join(MODEL_DIR, "rf_model.joblib"))

    xgb = XGBClassifier()
    xgb.load_model(os.path.join(MODEL_DIR, "xgb_model.json"))

    fnn = joblib.load(os.path.join(MODEL_DIR, "fnn_model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.joblib"))
    explainer = shap.TreeExplainer(xgb)
    return rf, xgb, fnn, scaler, feature_cols, explainer


try:
    rf_model, xgb_model, fnn_model, scaler, feature_cols, shap_explainer = load_artifacts()
except Exception as e:
    st.error(
        f"Gagal memuat artefak dari `{MODEL_DIR}`. "
        f"Pastikan seluruh file `.joblib` dan `xgb_model.json` tersedia.\n\nDetail: {e}"
    )
    st.stop()

comp_path = os.path.join(MODEL_DIR, "model_comparison.csv")
comp_df = pd.read_csv(comp_path) if os.path.exists(comp_path) else None


# ------------------------------------------------------------------
# Fungsi Helper Header Kampus (Logo IBS di Pojok Kanan Atas)
# ------------------------------------------------------------------
def render_page_header(title_text, subtitle_text):
    hdr_l, hdr_r = st.columns([3.2, 1.2])
    with hdr_l:
        st.markdown(
            f"<h2 style='color:{NAVY}; margin-top:0; margin-bottom:0.15rem;'>{title_text}</h2>",
            unsafe_allow_html=True,
        )
        st.caption(subtitle_text)
    with hdr_r:
        if LOGO_URI:
            st.markdown(
                f"""
                <div class="campus-logo-box">
                    <img src="{LOGO_URI}" alt="Logo IBS">
                    <div class="campus-logo-text">Institut<br>Buatan<br>Safwa</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='campus-logo-box'><div class='campus-logo-text'>Institut Buatan Safwa</div></div>",
                unsafe_allow_html=True,
            )


# ------------------------------------------------------------------
# Fungsi Helper Prediksi Batch & Data Bawaan
# ------------------------------------------------------------------
def run_batch_prediction(df):
    """Menjalankan prediksi 3 model sekaligus untuk DataFrame."""
    result_df = df.copy()
    X_b = result_df[feature_cols]
    X_b_s = scaler.transform(X_b)

    pred_fnn = fnn_model.predict(X_b_s)
    prob_fnn = fnn_model.predict_proba(X_b_s)[:, 1] * 100
    pred_rf = rf_model.predict(X_b)
    prob_rf = rf_model.predict_proba(X_b)[:, 1] * 100
    pred_xgb = xgb_model.predict(X_b)
    prob_xgb = xgb_model.predict_proba(X_b)[:, 1] * 100

    result_df["Proyeksi_FNN"] = np.where(pred_fnn == 1, "Lulus", "Perlu Bantuan")
    result_df["Prob_FNN_%"] = np.round(prob_fnn, 1)
    result_df["Proyeksi_RF"] = np.where(pred_rf == 1, "Lulus", "Perlu Bantuan")
    result_df["Prob_RF_%"] = np.round(prob_rf, 1)
    result_df["Proyeksi_XGB"] = np.where(pred_xgb == 1, "Lulus", "Perlu Bantuan")
    result_df["Prob_XGB_%"] = np.round(prob_xgb, 1)
    return result_df


@st.cache_data(show_spinner="Memproses seluruh data...")
def load_initial_data():
    """Memuat seluruh CSV bawaan saat aplikasi pertama kali dijalankan."""
    if os.path.exists(DEFAULT_CSV_PATH):
        try:
            raw_df = pd.read_csv(DEFAULT_CSV_PATH)
            if not raw_df.empty and all(c in raw_df.columns for c in feature_cols):
                return run_batch_prediction(raw_df), "student_performance_75k.csv"
        except Exception:
            pass
    return None, None


# ------------------------------------------------------------------
# Preset & Skala Kualitatif
# ------------------------------------------------------------------
SCALE_LABELS = {
    "Sangat Rendah (1.5)": 1.5,
    "Rendah (3.5)": 3.5,
    "Cukup (5.0)": 5.0,
    "Tinggi (7.5)": 7.5,
    "Sangat Tinggi (9.0)": 9.0,
}
SCALE_KEYS = list(SCALE_LABELS.keys())


def value_to_scale_index(val):
    vals = list(SCALE_LABELS.values())
    return int(np.argmin([abs(v - val) for v in vals]))


PRESETS = {
    "Input Manual / Rata-rata Kelas": {
        "computer_score": 72.0, "math_score": 65.0, "science_score": 68.0,
        "english_score": 70.0, "history_score": 66.0, "previous_gpa": 2.80,
        "quiz_avg": 62.0, "digital_literacy": 5.0, "coding_practice_hours": 2.0,
        "tuition_hours": 5.0, "project_score": 65.0, "financial_stress": 5.0,
        "parent_involvement": 5.0,
    },
    "Contoh: Mahasiswa Aman": {
        "computer_score": 90.0, "math_score": 86.0, "science_score": 88.0,
        "english_score": 84.0, "history_score": 80.0, "previous_gpa": 3.70,
        "quiz_avg": 85.0, "digital_literacy": 7.5, "coding_practice_hours": 5.0,
        "tuition_hours": 8.0, "project_score": 88.0, "financial_stress": 1.5,
        "parent_involvement": 7.5,
    },
    "Contoh: Mahasiswa Perlu Bantuan": {
        "computer_score": 42.0, "math_score": 38.0, "science_score": 45.0,
        "english_score": 48.0, "history_score": 46.0, "previous_gpa": 1.60,
        "quiz_avg": 38.0, "digital_literacy": 1.5, "coding_practice_hours": 0.5,
        "tuition_hours": 1.0, "project_score": 40.0, "financial_stress": 9.0,
        "parent_involvement": 1.5,
    },
}

if "history" not in st.session_state:
    st.session_state.history = []
if "last_single" not in st.session_state:
    st.session_state.last_single = None
if "last_batch" not in st.session_state:
    init_df, init_name = load_initial_data()
    st.session_state.last_batch = init_df
    st.session_state.last_batch_name = init_name
if "selected_preset" not in st.session_state:
    st.session_state.selected_preset = "Input Manual / Rata-rata Kelas"


# ------------------------------------------------------------------
# Fungsi Helper Prediksi Individu & Visualisasi
# ------------------------------------------------------------------
def predict_all_models(input_df):
    ordered_df = input_df[feature_cols]
    scaled = scaler.transform(ordered_df)

    rf_pred = int(rf_model.predict(ordered_df)[0])
    rf_prob = float(rf_model.predict_proba(ordered_df)[0][1])

    xgb_pred = int(xgb_model.predict(ordered_df)[0])
    xgb_prob = float(xgb_model.predict_proba(ordered_df)[0][1])

    fnn_pred = int(fnn_model.predict(scaled)[0])
    fnn_prob = float(fnn_model.predict_proba(scaled)[0][1])

    return {
        "FNN (MLP)": (fnn_pred, fnn_prob),
        "Random Forest": (rf_pred, rf_prob),
        "XGBoost": (xgb_pred, xgb_prob),
    }


def generate_recommendations(vals):
    tips = []
    if vals["computer_score"] < 60 or vals["math_score"] < 60:
        tips.append("Jadwalkan kelas tambahan untuk Matematika dan Komputer (2 indikator terkuat).")
    if vals["previous_gpa"] < 2.5:
        tips.append("Pantau progres tugas & kuis sejak awal semester untuk menaikkan tren IPK.")
    if vals["quiz_avg"] < 55:
        tips.append("Berikan latihan soal berkala karena rata-rata kuis berkorelasi kuat dengan kelulusan.")
    if vals["financial_stress"] >= 7.0:
        tips.append("Tekanan finansial tinggi berdampak negatif pada proyeksi. Tawarkan opsi beasiswa atau konsultasi biaya.")
    if vals["tuition_hours"] < 3.0 and vals["parent_involvement"] < 4.0:
        tips.append("Arahkan mahasiswa ke sesi bimbingan rutin dan komunikasikan progres kepada wali/orang tua.")
    if not tips:
        tips.append("Kondisi akademik dan dukungan belajar berada pada kategori aman. Pertahankan konsistensi.")
        tips.append("Arahkan mahasiswa untuk mengikuti program pengayaan, proyek riset, atau mentoring sebaya guna mengoptimalkan potensi.")
    return tips


def make_donut_chart(prob_percent, label_text):
    fig, ax = plt.subplots(figsize=(3.1, 3.1), facecolor="#FFFFFF")
    sizes = [max(prob_percent, 0.1), max(100 - prob_percent, 0.1)]
    ax.pie(
        sizes,
        colors=[NAVY, AMBER],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.34, "edgecolor": "#FFFFFF", "linewidth": 2},
    )
    ax.text(0, 0.05, f"{prob_percent:.0f}%", ha="center", va="center", fontsize=22, fontweight="bold", color=NAVY)
    ax.text(0, -0.22, label_text, ha="center", va="center", fontsize=8.5, color=TEXT_MUTED)
    ax.set_aspect("equal")
    plt.tight_layout(pad=0.2)
    return fig


def make_comparison_bar_chart(df):
    fig, ax = plt.subplots(figsize=(6.8, 3.2), facecolor="#FFFFFF")
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.28

    b1 = ax.bar(x - width, df["Accuracy"], width, label="Accuracy", color=NAVY)
    b2 = ax.bar(x, df["F1-Score (Macro)"], width, label="F1-Macro", color=AMBER)
    b3 = ax.bar(x + width, df["Recall"], width, label="Recall (Macro)", color="#64748B")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9, fontweight="bold", color=TEXT_DARK)
    ax.set_ylim(0.65, 0.96)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fontsize=8.5)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h*100:.1f}%", ha="center", va="bottom", fontsize=7.5, color=TEXT_DARK)

    plt.tight_layout()
    return fig


def get_model_accuracy(model_name):
    if comp_df is not None:
        row = comp_df[comp_df["Model"] == model_name]
        if not row.empty:
            return float(row["Accuracy"].values[0]) * 100
    return 89.75


# ------------------------------------------------------------------
# Sidebar (Profil Prof. Ali Sadiqin + Navigasi)
# ------------------------------------------------------------------
with st.sidebar:
    avatar_html = (
        f'<img class="profile-photo" src="{DOSEN_URI}" alt="Prof. Ali Sadiqin">'
        if DOSEN_URI
        else '<div class="profile-avatar">AS</div>'
    )
    st.markdown(
        f"""
        <div class="profile-box">
            {avatar_html}
            <p class="profile-name">Prof. Ali Sadiqin, M.Kom., Ph.D.</p>
            <p class="profile-role">Wali Akademik &amp; Guru Besar<br>Institut Buatan Safwa</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio(
        "Menu Navigasi",
        [
            "Dashboard Prediksi",
            "Perbandingan & Evaluasi Model",
            "Riwayat & Ekspor",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    selected_model = st.selectbox(
        "Model Utama",
        ["FNN (MLP)", "Random Forest", "XGBoost"],
        index=0,
        help="FNN (MLP) unggul di akurasi umum (89,75%). XGBoost unggul untuk deteksi dini mahasiswa berisiko (Recall 85%).",
    )
    st.caption("Semester Ganjil 2026")

# ------------------------------------------------------------------
# MENU 1: DASHBOARD PREDIKSI (INPUT → HASIL LENGKAP → SHAP)
# ------------------------------------------------------------------
if page == "Dashboard Prediksi":
    render_page_header(
        "Dashboard Prediksi",
        "Masukkan data mahasiswa atau kelola data kelas (CSV) untuk melihat hasil prediksi, perbandingan 3 model, dan analisis faktor SHAP.",
    )

    tab_single, tab_batch = st.tabs(["Input Individu", "Data Kelas (CSV)"])

    # ---- TAB A: INPUT INDIVIDU ----
    with tab_single:
        top_a, top_b = st.columns([1.4, 1])
        with top_a:
            student_name = st.text_input("Nama / NIM Mahasiswa", value=f"MHS-{len(st.session_state.history)+1:03d}")
        with top_b:
            preset_choice = st.selectbox(
                "Gunakan Skenario Contoh",
                list(PRESETS.keys()),
                index=list(PRESETS.keys()).index(st.session_state.selected_preset),
            )
            st.session_state.selected_preset = preset_choice

        pv = PRESETS[preset_choice]

        with st.form("simulasi_form"):
            c_left, c_right = st.columns([1.25, 1])

            with c_left:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Nilai Akademik &amp; Evaluasi</div>", unsafe_allow_html=True)
                    r1a, r1b = st.columns(2)
                    computer_score = r1a.number_input("Computer (0–100)", 0.0, 100.0, float(pv["computer_score"]), 0.5)
                    math_score = r1b.number_input("Math (0–100)", 0.0, 100.0, float(pv["math_score"]), 0.5)

                    r2a, r2b = st.columns(2)
                    science_score = r2a.number_input("Science (0–100)", 0.0, 100.0, float(pv["science_score"]), 0.5)
                    english_score = r2b.number_input("English (0–100)", 0.0, 100.0, float(pv["english_score"]), 0.5)

                    r3a, r3b = st.columns(2)
                    history_score = r3a.number_input("History (0–100)", 0.0, 100.0, float(pv["history_score"]), 0.5)
                    quiz_avg = r3b.number_input("Rata-rata Kuis (0–100)", 0.0, 100.0, float(pv["quiz_avg"]), 0.5)

                    r4a, r4b = st.columns(2)
                    project_score = r4a.number_input("Skor Proyek (0–100)", 0.0, 100.0, float(pv["project_score"]), 0.5)
                    previous_gpa = r4b.number_input("IPK Semester Lalu (0–4)", 0.0, 4.0, float(pv["previous_gpa"]), 0.01)

            with c_right:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Aktivitas &amp; Kondisi Non-Akademik</div>", unsafe_allow_html=True)
                    h1, h2 = st.columns(2)
                    coding_practice_hours = h1.number_input("Latihan Coding (jam)", 0.0, 15.0, float(pv["coding_practice_hours"]), 0.5)
                    tuition_hours = h2.number_input("Bimbingan / Les (jam)", 0.0, 20.0, float(pv["tuition_hours"]), 0.5)

                    dig_label = st.selectbox("Tingkat Literasi Digital", SCALE_KEYS, index=value_to_scale_index(pv["digital_literacy"]))
                    fin_label = st.selectbox("Tingkat Tekanan Finansial", SCALE_KEYS, index=value_to_scale_index(pv["financial_stress"]))
                    par_label = st.selectbox("Keterlibatan Orang Tua / Wali", SCALE_KEYS, index=value_to_scale_index(pv["parent_involvement"]))

            submitted = st.form_submit_button("Jalankan Analisis & Tampilkan Dashboard", type="primary", use_container_width=True)

        if submitted:
            input_dict = {
                "computer_score": computer_score,
                "math_score": math_score,
                "science_score": science_score,
                "english_score": english_score,
                "previous_gpa": previous_gpa,
                "quiz_avg": quiz_avg,
                "digital_literacy": SCALE_LABELS[dig_label],
                "coding_practice_hours": coding_practice_hours,
                "history_score": history_score,
                "tuition_hours": tuition_hours,
                "project_score": project_score,
                "financial_stress": SCALE_LABELS[fin_label],
                "parent_involvement": SCALE_LABELS[par_label],
            }
            input_df = pd.DataFrame([input_dict])
            preds = predict_all_models(input_df)
            tips = generate_recommendations(input_dict)

            st.session_state.last_single = {
                "name": student_name,
                "input_df": input_df,
                "input_dict": input_dict,
                "preds": preds,
                "tips": tips,
            }

            main_pred, main_prob = preds[selected_model]
            st.session_state.history.append({
                "Sumber": "Individu",
                "Mahasiswa": student_name,
                "Model_Utama": selected_model,
                "Status": "Proyeksi Lulus" if main_pred == 1 else "Perlu Bantuan",
                "Probabilitas": f"{main_prob*100:.1f}%",
                "FNN (MLP)": f"{preds['FNN (MLP)'][1]*100:.1f}%",
                "Random Forest": f"{preds['Random Forest'][1]*100:.1f}%",
                "XGBoost": f"{preds['XGBoost'][1]*100:.1f}%",
                "Computer": computer_score,
                "Math": math_score,
                "GPA": previous_gpa,
            })

            new_row = run_batch_prediction(input_df)
            if st.session_state.last_batch is not None:
                st.session_state.last_batch = pd.concat(
                    [new_row, st.session_state.last_batch], ignore_index=True
                )
            else:
                st.session_state.last_batch = new_row
                st.session_state.last_batch_name = "Data Simulasi"

        # ---- DASHBOARD HASIL LENGKAP (INDIVIDU) ----
        if st.session_state.last_single is not None:
            ls = st.session_state.last_single
            main_pred, main_prob = ls["preds"][selected_model]
            agree_count = sum(1 for p, _ in ls["preds"].values() if p == main_pred)

            st.divider()
            st.markdown(f"<h3 style='color:{NAVY}; margin-bottom:0.5rem;'>Hasil Analisis — {ls['name']}</h3>", unsafe_allow_html=True)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f"""
                    <div class="kpi-card-dark">
                        <div class="kpi-label">Status ({selected_model})</div>
                        <div class="kpi-value" style="font-size:1.35rem;">{'Proyeksi Lulus' if main_pred == 1 else 'Perlu Bantuan'}</div>
                        <div class="kpi-sub">Peluang {main_prob*100:.1f}%</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Konsensus Model</div>
                        <div class="kpi-value">{agree_count}/3</div>
                        <div class="kpi-sub">Model Sepakat</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">IPK Sebelumnya</div>
                        <div class="kpi-value">{ls['input_dict']['previous_gpa']:.2f}</div>
                        <div class="kpi-sub">Skala 0.00 – 4.00</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""
                    <div class="kpi-card">
                        <div class="kpi-label">Akurasi Model</div>
                        <div class="kpi-value">{get_model_accuracy(selected_model):.1f}%</div>
                        <div class="kpi-sub">Uji 15.000 data</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            res_l, res_r = st.columns([1, 1.6])
            with res_l:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Probabilitas Kelulusan</div>", unsafe_allow_html=True)
                    st.pyplot(make_donut_chart(main_prob * 100, "Peluang Lulus"), use_container_width=True)
                    badge = '<span class="badge-pass">Proyeksi Lulus</span>' if main_pred == 1 else '<span class="badge-risk">Perlu Bantuan</span>'
                    st.markdown(f"<p style='text-align:center; margin-top:0.25rem;'>{badge}</p>", unsafe_allow_html=True)

            with res_r:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Perbandingan 3 Model pada Data Ini</div>", unsafe_allow_html=True)
                    m1, m2, m3 = st.columns(3)
                    for col_ui, (m_name, (m_pred, m_prob)) in zip([m1, m2, m3], ls["preds"].items()):
                        col_ui.metric(m_name, "Lulus" if m_pred == 1 else "Bantuan", f"{m_prob*100:.1f}%")
                    st.markdown("**Rekomendasi Tindak Lanjut:**")
                    for tip in ls["tips"]:
                        st.markdown(f"- {tip}")

            with st.container(border=True):
                st.markdown("<div class='panel-title'>Alasan Prediksi (Local SHAP — XGBoost)</div>", unsafe_allow_html=True)
                local_df = ls["input_df"][feature_cols]
                sv = shap_explainer.shap_values(local_df)[0]
                local_shap = pd.Series(sv, index=feature_cols).sort_values()

                fig, ax = plt.subplots(figsize=(8.2, 3.8), facecolor="#FFFFFF")
                colors = [AMBER if v < 0 else NAVY for v in local_shap.values]
                ax.barh(local_shap.index, local_shap.values, color=colors)
                ax.axvline(0, color="#64748B", linewidth=0.9)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.set_xlabel("Kontribusi SHAP (Navy = Mendorong Lulus, Amber = Menurunkan Peluang)")
                plt.tight_layout()
                st.pyplot(fig, use_container_width=True)

    # ---- TAB B: DATA KELAS (CSV BAWAAN + TAMBAH DATA) ----
    with tab_batch:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>Unggah Data Kelas (CSV)</div>", unsafe_allow_html=True)
            mode_upload = st.radio(
                "Mode penambahan data:",
                ["Gabungkan ke data yang ada (Append)", "Ganti seluruh data"],
                horizontal=True,
            )
            uploaded = st.file_uploader(
                "Unggah Data Kelas",
                type=["csv"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                try:
                    uploaded.seek(0)
                    raw_bytes = uploaded.getvalue()
                    if len(raw_bytes) == 0:
                        st.error("File CSV terbaca 0 bytes (kosong). Hapus file dari kotak unggah, refresh halaman (Ctrl+F5), lalu unggah ulang.")
                    else:
                        batch_df = pd.read_csv(io.BytesIO(raw_bytes))
                        if batch_df.empty:
                            st.error("File CSV tidak memiliki baris data.")
                        else:
                            missing = [c for c in feature_cols if c not in batch_df.columns]
                            if missing:
                                st.error(f"Kolom berikut tidak ditemukan: {missing}")
                            else:
                                new_batch = run_batch_prediction(batch_df)
                                if mode_upload.startswith("Gabungkan") and st.session_state.last_batch is not None:
                                    st.session_state.last_batch = pd.concat(
                                        [st.session_state.last_batch, new_batch],
                                        ignore_index=True,
                                    )
                                    st.session_state.last_batch_name = f"Gabungan (+{uploaded.name})"
                                    st.success(f"{len(new_batch)} baris dari **{uploaded.name}** berhasil ditambahkan!")
                                else:
                                    st.session_state.last_batch = new_batch
                                    st.session_state.last_batch_name = uploaded.name
                                    st.success(f"Data diganti dengan **{uploaded.name}** ({len(new_batch)} baris).")
                except pd.errors.EmptyDataError:
                    st.error("File CSV kosong atau tidak memiliki kolom yang bisa dibaca.")
                except Exception as e:
                    st.error(f"Gagal memproses file CSV: {e}")

        if st.session_state.last_batch is not None:
            bdf = st.session_state.last_batch
            file_name = st.session_state.get("last_batch_name", "Data Kelas")
            col_map = {
                "FNN (MLP)": "Proyeksi_FNN",
                "Random Forest": "Proyeksi_RF",
                "XGBoost": "Proyeksi_XGB",
            }
            active_col = col_map[selected_model]
            total_b = len(bdf)
            pass_b = int((bdf[active_col] == "Lulus").sum())
            risk_b = total_b - pass_b
            pct_pass = (pass_b / total_b) * 100 if total_b > 0 else 0
            null_count = int(bdf[feature_cols].isna().sum().sum())

            st.divider()
            st.markdown(f"<h3 style='color:{NAVY}; margin-bottom:0.5rem;'>Overview Hasil Data </h3>", unsafe_allow_html=True)

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                st.markdown(f'<div class="kpi-card-dark"><div class="kpi-label">Total Mahasiswa</div><div class="kpi-value">{total_b:,}</div><div class="kpi-sub">{len(feature_cols)} fitur &bull; {null_count} missing</div></div>', unsafe_allow_html=True)
            with b2:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Proyeksi Lulus</div><div class="kpi-value">{pass_b:,}</div><div class="kpi-sub">{pct_pass:.1f}% dari kelas</div></div>', unsafe_allow_html=True)
            with b3:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Perlu Bantuan</div><div class="kpi-value">{risk_b:,}</div><div class="kpi-sub">{100-pct_pass:.1f}% prioritas</div></div>', unsafe_allow_html=True)
            with b4:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">Akurasi ({selected_model})</div><div class="kpi-value">{get_model_accuracy(selected_model):.1f}%</div><div class="kpi-sub">Uji 15.000 data</div></div>', unsafe_allow_html=True)

            st.write("")
            with st.container(border=True):
                st.markdown("<div class='panel-title'>Ringkasan Rata-rata Akademik</div>", unsafe_allow_html=True)
                ov1, ov2, ov3, ov4 = st.columns(4)
                ov1.metric("Rata-rata IPK", f"{bdf['previous_gpa'].mean():.2f}")
                ov2.metric("Rata-rata Computer", f"{bdf['computer_score'].mean():.1f}")
                ov3.metric("Rata-rata Math", f"{bdf['math_score'].mean():.1f}")
                ov4.metric("Rata-rata Tekanan Finansial", f"{bdf['financial_stress'].mean():.1f}")

            bl, br = st.columns([1, 1.8])
            with bl:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Proporsi Kelulusan Kelas</div>", unsafe_allow_html=True)
                    st.pyplot(make_donut_chart(pct_pass, "Proyeksi Lulus"), use_container_width=True)
            with br:
                with st.container(border=True):
                    st.markdown("<div class='panel-title'>Perbandingan Jumlah Lulus vs Perlu Bantuan (3 Model)</div>", unsafe_allow_html=True)
                    summary_df = pd.DataFrame({
                        "Model": ["FNN (MLP)", "Random Forest", "XGBoost"],
                        "Lulus": [
                            int((bdf["Proyeksi_FNN"] == "Lulus").sum()),
                            int((bdf["Proyeksi_RF"] == "Lulus").sum()),
                            int((bdf["Proyeksi_XGB"] == "Lulus").sum()),
                        ],
                        "Perlu Bantuan": [
                            int((bdf["Proyeksi_FNN"] == "Perlu Bantuan").sum()),
                            int((bdf["Proyeksi_RF"] == "Perlu Bantuan").sum()),
                            int((bdf["Proyeksi_XGB"] == "Perlu Bantuan").sum()),
                        ],
                    })
                    st.dataframe(summary_df, use_container_width=True, hide_index=True)

            with st.container(border=True):
                st.markdown("<div class='panel-title'>Pratinjau 5 Data Pertama</div>", unsafe_allow_html=True)
                st.dataframe(bdf.head(5), use_container_width=True, hide_index=True)

            with st.container(border=True):
                st.markdown(f"<div class='panel-title'>Seluruh Hasil Prediksi ({len(bdf):,} baris)</div>", unsafe_allow_html=True)
                st.dataframe(bdf, use_container_width=True, hide_index=True)
                st.download_button(
                    "Unduh Seluruh Hasil Evaluasi Kelas (CSV)",
                    data=bdf.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_evaluasi_kelas.csv",
                    mime="text/csv",
                )
        else:
            st.info("Belum ada data kelas bawaan (`data/student_performance_75k.csv`). Unggah file CSV di atas atau jalankan simulasi di tab **Input Individu**.")

# ------------------------------------------------------------------
# MENU 2: PERBANDINGAN & EVALUASI MODEL (BENCHMARK + GLOBAL SHAP)
# ------------------------------------------------------------------
elif page == "Perbandingan & Evaluasi Model":
    render_page_header(
        "Perbandingan & Evaluasi Model",
        "Hasil pengujian pada 15.000 data uji (stratified split 80:20 dari 75.000 data).",
    )

    if comp_df is not None:
        with st.container(border=True):
            st.markdown("<div class='panel-title'>Tabel &amp; Grafik Metrik Evaluasi</div>", unsafe_allow_html=True)
            st.dataframe(comp_df.style.format(precision=4), use_container_width=True, hide_index=True)
            st.pyplot(make_comparison_bar_chart(comp_df), use_container_width=True)

    cm_path = os.path.join(MODEL_DIR, "confusion_matrices.png")
    if os.path.exists(cm_path):
        with st.container(border=True):
            st.markdown("<div class='panel-title'>Confusion Matrix Ketiga Model</div>", unsafe_allow_html=True)
            st.image(cm_path, use_container_width=True)
            st.markdown(
                "- **FNN (MLP):** Akurasi umum tertinggi (**89,75%**, F1-Macro **82,76%**).\n"
                "- **XGBoost:** Paling sensitif sebagai *Early Warning System* dengan **Recall kelas Perlu Bantuan tertinggi (85%)**.\n"
                "- **Random Forest:** Keseimbangan *Precision–Recall* yang stabil sebagai pembanding."
            )

    shap_path = os.path.join(MODEL_DIR, "shap_summary.png")
    if os.path.exists(shap_path):
        with st.container(border=True):
            st.markdown("<div class='panel-title'>Global Feature Importance (SHAP Summary Plot — XGBoost)</div>", unsafe_allow_html=True)
            st.image(shap_path, use_container_width=True)
            st.markdown(
                "- **5 Faktor Paling Berpengaruh:** **computer_score**, **math_score**, **science_score**, **previous_gpa**, dan **english_score** menjadi indikator utama kelulusan.\n"
                "- **Faktor Penurun Peluang:** **financial_stress** adalah satu-satunya faktor yang menurunkan peluang lulus ketika nilainya tinggi."
            )

# ------------------------------------------------------------------
# MENU 3: RIWAYAT & EKSPOR
# ------------------------------------------------------------------
elif page == "Riwayat & Ekspor":
    render_page_header(
        "Riwayat Simulasi & Ekspor",
        "Kumpulan hasil simulasi individu pada sesi aktif yang dapat difilter dan diunduh.",
    )

    if not st.session_state.history:
        st.info("Belum ada riwayat simulasi. Jalankan analisis di menu **Dashboard Prediksi** terlebih dahulu.")
    else:
        hist_df = pd.DataFrame(st.session_state.history)
        filter_status = st.selectbox("Filter Status", ["Semua", "Proyeksi Lulus", "Perlu Bantuan"])
        if filter_status != "Semua":
            hist_df = hist_df[hist_df["Status"] == filter_status]

        with st.container(border=True):
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
            c1, c2 = st.columns([2, 1])
            c1.download_button(
                "Unduh Laporan Riwayat (CSV)",
                data=hist_df.to_csv(index=False).encode("utf-8"),
                file_name="riwayat_evaluasi_ibs.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if c2.button("Hapus Semua Riwayat", use_container_width=True):
                st.session_state.history = []
                st.session_state.last_single = None
                st.rerun()
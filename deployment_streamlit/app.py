import json
import sys
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import preprocessing_utils  # noqa: F401, E402 (diperlukan untuk unpickle PenangananOutlier)

st.set_page_config(
    page_title="Projek UAS Bengkod — Prediksi Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# CUSTOM CSS (TAMPILAN MODERN, PRESISI & RESPONSIF)
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.35rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-card {
        background: linear-gradient(135deg, #1E1B4B 0%, #4338CA 50%, #0284C7 100%);
        color: #FFFFFF;
        padding: 1.75rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.2rem;
        box-shadow: 0 12px 30px rgba(67, 56, 202, 0.24);
    }
    .hero-card h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.45rem 0;
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #E0E7FF;
        margin: 0 0 0.95rem 0;
        font-size: 0.98rem;
        line-height: 1.55;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.32);
        color: #FFFFFF;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        min-height: 120px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.6rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.5rem;
        color: #0F172A;
        font-weight: 800;
        line-height: 1.2;
        margin: 0.2rem 0;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #4F46E5;
        font-weight: 600;
    }
    .result-banner {
        border-radius: 16px;
        padding: 1.3rem 1.55rem;
        margin: 0.75rem 0 1rem 0;
        border: 1px solid transparent;
    }
    .result-low {
        background: #ECFDF5;
        border-color: #6EE7B7;
        color: #065F46;
    }
    .result-mid {
        background: #FFFBEB;
        border-color: #FCD34D;
        color: #92400E;
    }
    .result-high {
        background: #FEF2F2;
        border-color: #FCA5A5;
        color: #991B1B;
    }
    .result-title {
        font-size: 1.32rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .result-sub {
        font-size: 0.94rem;
        margin: 0;
        line-height: 1.5;
    }
    .section-tag {
        font-size: 0.92rem;
        font-weight: 700;
        color: #334155;
        margin: 0.55rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .factor-chip {
        background: #F1F5F9;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.87rem;
        color: #1E293B;
    }
    .sidebar-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin: 0.45rem 0 0.75rem 0;
    }
    .sidebar-card-title {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .sidebar-card-val {
        font-size: 1.15rem;
        font-weight: 800;
        color: #0F172A;
    }
    .sidebar-card-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# MEMUAT MODEL & METADATA
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model_terbaik.joblib")


@st.cache_data
def load_metadata():
    with open(BASE_DIR / "metadata.json", "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    metadata = load_metadata()
except Exception as error:
    st.error(f"Gagal memuat model atau metadata: {error}")
    st.stop()

feature_info = metadata["feature_info"]
features = metadata["features"]
metrics = metadata.get("metrics", {})

# ------------------------------------------------------------
# DATA REFERENSI REAL DARI EKSPERIMEN & EDA (UAS_Bengkod_mbeng.ipynb)
# ------------------------------------------------------------
MODEL_COMPARISON = pd.DataFrame(
    metadata.get(
        "model_comparison",
        [
            {
                "Skenario": "Skenario 3 - Tuning",
                "Model": "Bagging (Terbaik)",
                "Accuracy": 0.8164,
                "Precision": 0.6044,
                "Recall": 0.7741,
                "F1-Score": 0.6788,
                "Leakage": False,
            }
        ],
    )
)

FEATURE_IMPORTANCE = pd.DataFrame(
    metadata.get(
        "feature_importance",
        [
            {
                "Fitur": "akses_lamaran_linkedin",
                "Label": "Akses Lamaran LinkedIn",
                "Importance": 0.13542,
                "Std": 0.00220,
            }
        ],
    )
)

CLASSIFICATION_REPORT_DF = pd.DataFrame([
    {"Kelas": "0 — Tidak Ingin Pindah", "Precision": 0.9166, "Recall": 0.8305, "F1-Score": 0.8715, "Support": 3747},
    {"Kelas": "1 — Ingin Pindah Kerja", "Precision": 0.6044, "Recall": 0.7741, "F1-Score": 0.6788, "Support": 1253},
    {"Kelas": "Macro Average", "Precision": 0.7605, "Recall": 0.8023, "F1-Score": 0.7751, "Support": 5000},
    {"Kelas": "Weighted Average", "Precision": 0.8384, "Recall": 0.8164, "F1-Score": 0.8232, "Support": 5000},
])

CONFUSION_MATRIX_DF = pd.DataFrame([
    {"Aktual": "Tidak Pindah (0)", "Prediksi": "Tidak Pindah (0)", "Jumlah": 3112, "Keterangan": "True Negative (TN)"},
    {"Aktual": "Tidak Pindah (0)", "Prediksi": "Ingin Pindah (1)", "Jumlah": 635, "Keterangan": "False Positive (FP)"},
    {"Aktual": "Ingin Pindah (1)", "Prediksi": "Tidak Pindah (0)", "Jumlah": 283, "Keterangan": "False Negative (FN)"},
    {"Aktual": "Ingin Pindah (1)", "Prediksi": "Ingin Pindah (1)", "Jumlah": 970, "Keterangan": "True Positive (TP)"},
])

TUNING_SUMMARY_DF = pd.DataFrame([
    {
        "Kategori Model": "Bagging (Random Forest)",
        "Best CV F1": 0.6927,
        "Test F1": 0.6788,
        "Parameter Optimal": "n_estimators=100, max_depth=12, min_samples_leaf=2, class_weight='balanced'",
    },
    {
        "Kategori Model": "Voting Classifier (Soft)",
        "Best CV F1": 0.6873,
        "Test F1": 0.6718,
        "Parameter Optimal": "lr__C=1, knn__n_neighbors=7, dt__max_depth=5, class_weight='balanced'",
    },
    {
        "Kategori Model": "Konvensional (Logistic Regression)",
        "Best CV F1": 0.6761,
        "Test F1": 0.6695,
        "Parameter Optimal": "C=0.1, solver='lbfgs', class_weight='balanced'",
    },
])

TARGET_DIST_DF = pd.DataFrame([
    {"Kelas": 0, "Kategori": "Tidak Ingin Pindah Kerja", "Jumlah Peserta": 18737, "Persentase (%)": 74.95},
    {"Kelas": 1, "Kategori": "Ingin Pindah Kerja", "Jumlah Peserta": 6263, "Persentase (%)": 25.05},
])

MISSING_DATA_DF = pd.DataFrame([
    {"Kolom": "tipe_perusahaan", "Jumlah Missing": 8061, "Persentase (%)": 32.24, "Penanganan": "Imputasi Modus (Train)"},
    {"Kolom": "ukuran_perusahaan", "Jumlah Missing": 7719, "Persentase (%)": 30.88, "Penanganan": "Perbaikan 'Oct-49' + Modus"},
    {"Kolom": "jenis_kelamin", "Jumlah Missing": 5944, "Persentase (%)": 23.78, "Penanganan": "Placeholder -> NaN + Modus"},
    {"Kolom": "jurusan", "Jumlah Missing": 3743, "Persentase (%)": 14.97, "Penanganan": "Placeholder -> NaN + Modus"},
    {"Kolom": "persentase_kenaikan_gaji", "Jumlah Missing": 1391, "Persentase (%)": 5.56, "Penanganan": "Imputasi Median (Train)"},
    {"Kolom": "skor_kepuasan_kerja", "Jumlah Missing": 1338, "Persentase (%)": 5.35, "Penanganan": "Validasi [0-100] + Median"},
    {"Kolom": "jarak_rumah_ke_kantor_km", "Jumlah Missing": 1238, "Persentase (%)": 4.95, "Penanganan": "Validasi >=0 + Median"},
    {"Kolom": "skor_tes_awal", "Jumlah Missing": 749, "Persentase (%)": 3.00, "Penanganan": "Validasi [0-100] + Median"},
    {"Kolom": "pendidikan", "Jumlah Missing": 683, "Persentase (%)": 2.73, "Penanganan": "Placeholder -> NaN + Modus"},
    {"Kolom": "jeda_pindah_kerja_thn", "Jumlah Missing": 551, "Persentase (%)": 2.20, "Penanganan": "Parsing Teks + Median"},
    {"Kolom": "indeks_pembangunan_kota", "Jumlah Missing": 521, "Persentase (%)": 2.08, "Penanganan": "Koreksi 10x + Median"},
    {"Kolom": "status_kuliah", "Jumlah Missing": 511, "Persentase (%)": 2.04, "Penanganan": "Normalisasi Teks + Modus"},
    {"Kolom": "jam_pelatihan", "Jumlah Missing": 468, "Persentase (%)": 1.87, "Penanganan": "Validasi [0-500] + Median"},
    {"Kolom": "sumber_info", "Jumlah Missing": 98, "Persentase (%)": 0.39, "Penanganan": "Placeholder -> NaN + Modus"},
    {"Kolom": "lama_pengalaman_thn", "Jumlah Missing": 84, "Persentase (%)": 0.34, "Penanganan": "Parsing Teks + Median"},
    {"Kolom": "estimasi_gaji_bulanan_juta", "Jumlah Missing": 84, "Persentase (%)": 0.34, "Penanganan": "Validasi >=0 + Median"},
])

ANOMALI_AUDIT_DF = pd.DataFrame([
    {"Masalah Data": "Target Leakage (`sudah_ajukan_resign`)", "Temuan": "25.000 baris (86.7% korelasi resign)", "Tindakan": "Dihapus dari fitur Soal 3–6"},
    {"Masalah Data": "Profil Duplikat Lintas Train/Test", "Temuan": "5.842 baris profil berulang (19.158 unik)", "Tindakan": "Split & CV memakai `StratifiedGroupKFold`"},
    {"Masalah Data": "Kardinalitas `kode_departemen_asal`", "Temuan": "14.944 kategori unik campuran `-` dan `_`", "Tindakan": "Dipecah menjadi `departemen_asal` (5) & `region_asal` (5)"},
    {"Masalah Data": "Artefak Excel `ukuran_perusahaan`", "Temuan": "1.935 baris tertulis `'Oct-49'`", "Tindakan": "Dikonversi kembali ke `'10-49'`"},
    {"Masalah Data": "Pergeseran Desimal `indeks_pembangunan_kota`", "Temuan": "83 baris bernilai > 1.0 (skala 10x)", "Tindakan": "Dibagi 10 agar kembali ke rentang `[0, 1]`"},
    {"Masalah Data": "Format Teks Pengalaman & Jeda Kerja", "Temuan": "5.537 & 7.491 baris berisi teks (`<1`, `>20`, `Belum pernah`)", "Tindakan": "Diparsing menjadi angka numerik"},
    {"Masalah Data": "Placeholder & Inkonsistensi Penulisan", "Temuan": "Spasi berlebih, kapitalisasi, `-`, `?`, `tidak diisi`", "Tindakan": "Standardisasi lowercase/strip & ubah ke `NaN`"},
    {"Masalah Data": "Nilai Ekstrem/Invalid Numerik", "Temuan": "`jam_pelatihan <0 / >500`, `skor_tes_awal >100`", "Tindakan": "Ditandai `NaN` + clipping IQR 1.5 pada train"},
])

LABEL_FITUR = {
    "kode_kota": "Kode Kota",
    "indeks_pembangunan_kota": "Indeks Pembangunan Kota (0–1)",
    "jenis_kelamin": "Jenis Kelamin",
    "pengalaman_relevan": "Pengalaman Relevan",
    "status_kuliah": "Status Kuliah",
    "pendidikan": "Pendidikan Terakhir",
    "jurusan": "Jurusan",
    "lama_pengalaman_thn": "Lama Pengalaman (Tahun)",
    "ukuran_perusahaan": "Ukuran Perusahaan (Karyawan)",
    "tipe_perusahaan": "Tipe Perusahaan",
    "jeda_pindah_kerja_thn": "Jeda Pindah Kerja Terakhir (Tahun)",
    "jam_pelatihan": "Jam Pelatihan",
    "sumber_info": "Sumber Informasi",
    "skor_tes_awal": "Skor Tes Awal (0–100)",
    "jumlah_modul_selesai": "Jumlah Modul Selesai",
    "skor_kepuasan_kerja": "Skor Kepuasan Kerja (0–100)",
    "persentase_kenaikan_gaji": "Persentase Kenaikan Gaji (%)",
    "jarak_rumah_ke_kantor_km": "Jarak Rumah ke Kantor (km)",
    "kegiatan_ekstrakurikuler": "Kegiatan Ekstrakurikuler",
    "akses_lamaran_linkedin": "Aktivitas Lamaran di LinkedIn",
    "estimasi_gaji_bulanan_juta": "Estimasi Gaji Bulanan (Juta Rp)",
    "sertifikasi_it": "Sertifikasi IT",
    "departemen_asal": "Departemen Asal",
    "region_asal": "Region Asal",
}

GRUP_FITUR = {
    "👤 Profil & Pendidikan": [
        "jenis_kelamin",
        "pendidikan",
        "jurusan",
        "status_kuliah",
        "kode_kota",
        "indeks_pembangunan_kota",
    ],
    "💼 Pengalaman & Perusahaan": [
        "pengalaman_relevan",
        "lama_pengalaman_thn",
        "jeda_pindah_kerja_thn",
        "ukuran_perusahaan",
        "tipe_perusahaan",
        "departemen_asal",
        "region_asal",
    ],
    "📊 Kepuasan, Gaji & Aktivitas": [
        "akses_lamaran_linkedin",
        "skor_kepuasan_kerja",
        "persentase_kenaikan_gaji",
        "estimasi_gaji_bulanan_juta",
        "jarak_rumah_ke_kantor_km",
    ],
    "🎓 Pelatihan & Lainnya": [
        "jam_pelatihan",
        "skor_tes_awal",
        "jumlah_modul_selesai",
        "sertifikasi_it",
        "kegiatan_ekstrakurikuler",
        "sumber_info",
    ],
}

FITUR_KE_GRUP = {f: g for g, daftar in GRUP_FITUR.items() for f in daftar}

PRESET_DEFAULT = {k: v["default"] for k, v in feature_info.items()}
PRESETS = {
    "default": PRESET_DEFAULT,
    "low": {
        **PRESET_DEFAULT,
        "akses_lamaran_linkedin": "tidak pernah",
        "skor_kepuasan_kerja": 85.0,
        "persentase_kenaikan_gaji": 18.0,
        "indeks_pembangunan_kota": 0.92,
        "estimasi_gaji_bulanan_juta": 28.0,
        "lama_pengalaman_thn": 12.0,
        "status_kuliah": "tidak kuliah",
        "pengalaman_relevan": "ada",
        "ukuran_perusahaan": "1000-4999",
    },
    "mid": {
        **PRESET_DEFAULT,
        "akses_lamaran_linkedin": "kadang",
        "skor_kepuasan_kerja": 58.0,
        "persentase_kenaikan_gaji": 8.5,
        "indeks_pembangunan_kota": 0.75,
        "estimasi_gaji_bulanan_juta": 15.0,
        "lama_pengalaman_thn": 5.0,
        "status_kuliah": "tidak kuliah",
        "pengalaman_relevan": "ada",
        "ukuran_perusahaan": "50-99",
    },
    "high": {
        **PRESET_DEFAULT,
        "akses_lamaran_linkedin": "sering",
        "skor_kepuasan_kerja": 35.0,
        "persentase_kenaikan_gaji": 1.5,
        "indeks_pembangunan_kota": 0.55,
        "estimasi_gaji_bulanan_juta": 9.0,
        "lama_pengalaman_thn": 2.0,
        "status_kuliah": "kuliah penuh waktu",
        "pengalaman_relevan": "tidak ada",
        "ukuran_perusahaan": "<10",
    },
}

PRESET_LABEL_MAP = {
    "default": "Nilai Default (Median/Modus)",
    "low": "Profil Risiko Rendah (~11%)",
    "mid": "Profil Risiko Sedang (~61%)",
    "high": "Profil Risiko Tinggi (~92%)",
}


def apply_preset(preset_key: str):
    preset = PRESETS[preset_key]
    for fitur in features:
        info = feature_info[fitur]
        val = preset.get(fitur, info["default"])
        if info["type"] == "numeric":
            mn, mx = float(info["min"]), float(info["max"])
            if mn > mx:
                mn, mx = mx, mn
            v = min(max(float(val), mn), mx)
            st.session_state[f"inp_{fitur}"] = int(round(v)) if info.get("is_int", False) else float(v)
        elif info["type"] == "categorical":
            opts = info["options"]
            st.session_state[f"inp_{fitur}"] = val if val in opts else opts[0]
        else:
            st.session_state[f"inp_{fitur}"] = str(val)
    st.session_state["preset_label"] = preset_key


if "preset_initialized" not in st.session_state:
    apply_preset("low")
    st.session_state["preset_initialized"] = True


def predict_from_dict(data_dict: dict):
    df_row = pd.DataFrame([data_dict], columns=features)
    proba = model.predict_proba(df_row)[0] if hasattr(model, "predict_proba") else None
    kelas = list(model.classes_) if hasattr(model, "classes_") else [0, 1]
    if proba is not None and 0 in kelas and 1 in kelas:
        p_stay = float(proba[kelas.index(0)])
        p_leave = float(proba[kelas.index(1)])
    else:
        pred_raw = int(model.predict(df_row)[0])
        p_leave = float(pred_raw)
        p_stay = 1.0 - p_leave
    return df_row, p_stay, p_leave


def render_input(fitur: str):
    info = feature_info[fitur]
    label = LABEL_FITUR.get(fitur, fitur.replace("_", " ").title())
    key = f"inp_{fitur}"

    if info["type"] == "numeric":
        mn, mx = float(info["min"]), float(info["max"])
        if mn > mx:
            mn, mx = mx, mn
        if info.get("is_int", False):
            return st.number_input(label, min_value=int(mn), max_value=int(mx), step=1, key=key)
        return st.number_input(label, min_value=mn, max_value=mx, key=key)

    if info["type"] == "categorical":
        options = info["options"]
        return st.selectbox(
            label,
            options=options,
            format_func=lambda x: str(x).upper() if len(str(x)) <= 3 else str(x).title(),
            key=key,
        )

    return st.text_input(label, key=key)


# ------------------------------------------------------------
# SIDEBAR DASHBOARD (PROJEK UAS BENGKOD)
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎓 Projek UAS Bengkod")
    st.caption("Panel kontrol interaktif untuk simulasi profil peserta, pengaturan threshold prediksi, dan filter analitik.")

    st.markdown("#### ⚡ Simulasi Profil Peserta")
    if st.button("🟢 Profil Risiko Rendah (~11%)", width="stretch"):
        apply_preset("low")
        st.rerun()
    if st.button("🟡 Profil Risiko Sedang (~61%)", width="stretch"):
        apply_preset("mid")
        st.rerun()
    if st.button("🔴 Profil Risiko Tinggi (~92%)", width="stretch"):
        apply_preset("high")
        st.rerun()
    if st.button("🔄 Reset ke Default Dataset", width="stretch"):
        apply_preset("default")
        st.rerun()

    st.divider()
    st.markdown("#### 🎛️ Kontrol Prediksi & Tampilan")
    threshold = st.slider(
        "Threshold Keputusan Pindah Kerja",
        min_value=0.30,
        max_value=0.70,
        value=0.50,
        step=0.05,
        help="Probabilitas minimum untuk mengklasifikasikan peserta sebagai 'Ingin Pindah Kerja'.",
    )
    mode_skenario = st.radio(
        "Filter Tabel & Grafik Performa",
        options=["Semua Skenario (9 Model)", "Bebas Leakage Saja (6 Model)"],
        index=0,
    )
    tampilkan_detail_tabel = st.toggle("Tampilkan Detail Audit & Diagnostik", value=True)

    st.divider()
    st.markdown("#### 📍 Status Simulasi Aktif")
    active_key = st.session_state.get("preset_label", "low")
    active_name = PRESET_LABEL_MAP.get(active_key, "Kustom")
    last_pred = st.session_state.get("last_prediction")
    if last_pred:
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Prediksi Terakhir</div>
                <div class="sidebar-card-val">{last_pred['p_leave'] * 100:.1f}% Peluang Pindah</div>
                <div class="sidebar-card-sub">
                    Keputusan: <b>{last_pred['decision']}</b> (Threshold {last_pred['threshold']:.2f})<br>
                    Profil: {active_name}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">Profil Terpilih di Form</div>
                <div class="sidebar-card-val">{active_name}</div>
                <div class="sidebar-card-sub">Klik <b>Analisis &amp; Prediksi</b> untuk melihat hasil probabilitas.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### 📌 Ringkasan Proyek")
    sc1, sc2 = st.columns(2)
    sc1.metric("Total Data", "25.000")
    sc2.metric("Profil Unik", "19.158")
    sc3, sc4 = st.columns(2)
    sc3.metric("Fitur Bersih", f"{len(features)}")
    sc4.metric("F1 Terbaik", f"{metrics.get('f1_score', 0) * 100:.2f}%")
    st.caption("Model: Random Forest (Bagging) · Validasi: StratifiedGroupKFold · Bebas Leakage")


# ------------------------------------------------------------
# HERO HEADER & KPI CARDS
# ------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <h1>📊 Projek UAS Bengkod — Prediksi Keinginan Pindah Kerja</h1>
        <p>
            Dashboard analitik &amp; prediksi berbasis Machine Learning untuk memetakan risiko peserta berpindah kerja,
            membandingkan 9 eksperimen model secara transparan, serta mengaudit kualitas dan faktor pendorong dataset.
        </p>
        <div class="badge-row">
            <span class="badge">🌲 Random Forest ({metadata['model_name']})</span>
            <span class="badge">⚙️ {metadata['scenario']}</span>
            <span class="badge">🛡️ Bebas Target &amp; Duplicate Leakage</span>
            <span class="badge">🧪 25.000 Data · 19.158 Profil Unik · 24 Fitur</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
kpi_items = [
    (c1, "Model Terbaik", "Random Forest", f"{metadata['model_name']} · max_depth=12"),
    (c2, "F1-Score (Test)", f"{metrics.get('f1_score', 0) * 100:.2f}%", "Metrik Utama (≤ 0.68 Valid)"),
    (c3, "Accuracy (Test)", f"{metrics.get('accuracy', 0) * 100:.2f}%", "5.000 Data Uji (3.831 Unik)"),
    (c4, "Recall (Test)", f"{metrics.get('recall', 0) * 100:.2f}%", f"Precision {metrics.get('precision', 0) * 100:.2f}%"),
]
for col, lbl, val, sub in kpi_items:
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{lbl}</div>
                <div class="kpi-value">{val}</div>
                <div class="kpi-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------
# TAB NAVIGASI
# ------------------------------------------------------------
tab_pred, tab_perf, tab_eda, tab_about = st.tabs([
    "🔮 Prediksi Peserta",
    "📈 Performa & Evaluasi Model",
    "📊 Eksplorasi & Audit Data",
    "ℹ️ Metodologi & Daftar Fitur",
])

# === TAB 1: PREDIKSI ===
with tab_pred:
    st.markdown("#### Lengkapi Data Peserta")
    st.caption(
        "Atur nilai di bawah (atau pilih simulasi profil di panel **Projek UAS Bengkod** sebelah kiri), lalu klik **Analisis & Prediksi**."
    )

    input_data = {}
    used_features = set()

    with st.form("form_prediksi"):
        for grup_nama, daftar_fitur in GRUP_FITUR.items():
            fitur_tersedia = [f for f in daftar_fitur if f in features]
            if not fitur_tersedia:
                continue
            st.markdown(f'<div class="section-tag">{grup_nama}</div>', unsafe_allow_html=True)
            cols = st.columns(3)
            for idx, fitur in enumerate(fitur_tersedia):
                used_features.add(fitur)
                with cols[idx % 3]:
                    input_data[fitur] = render_input(fitur)

        sisa_fitur = [f for f in features if f not in used_features]
        if sisa_fitur:
            st.markdown('<div class="section-tag">Fitur Tambahan</div>', unsafe_allow_html=True)
            cols = st.columns(3)
            for idx, fitur in enumerate(sisa_fitur):
                with cols[idx % 3]:
                    input_data[fitur] = render_input(fitur)

        st.write("")
        tombol_prediksi = st.form_submit_button(
            "🚀 Analisis & Prediksi Keinginan Pindah Kerja",
            type="primary",
            width="stretch",
        )

    if tombol_prediksi:
        try:
            data_baru, p_stay, p_leave = predict_from_dict(input_data)
            hasil = 1 if p_leave >= threshold else 0
            keputusan_teks = "Ingin Pindah Kerja" if hasil == 1 else "Tidak Ingin Pindah Kerja"

            st.session_state["last_prediction"] = {
                "p_leave": p_leave,
                "p_stay": p_stay,
                "threshold": threshold,
                "decision": keputusan_teks,
            }

            if p_leave >= max(0.70, threshold + 0.15):
                css_cls = "result-high"
                judul = f"🔴 Risiko Tinggi — {keputusan_teks}"
                rekom = (
                    "Peserta menunjukkan sinyal kuat ingin berpindah kerja. "
                    "Disarankan segera dilakukan diskusi 1-on-1, evaluasi kompensasi/beban kerja, dan rencana pengembangan karier."
                )
            elif p_leave >= threshold:
                css_cls = "result-mid"
                judul = f"🟡 Risiko Sedang-Tinggi — {keputusan_teks}"
                rekom = (
                    "Probabilitas melampaui ambang keputusan yang dipilih. "
                    "Tinjau kepuasan kerja, peluang kenaikan gaji, dan keterlibatan peserta dalam tim secara berkala."
                )
            else:
                css_cls = "result-low"
                judul = f"🟢 Risiko Rendah — {keputusan_teks}"
                rekom = (
                    "Peserta diprediksi cenderung bertahan pada kondisi saat ini. "
                    "Pertahankan lingkungan kerja positif, apresiasi kinerja, dan kesempatan belajar yang relevan."
                )

            st.markdown(
                f"""
                <div class="result-banner {css_cls}">
                    <div class="result-title">{judul} &nbsp;({p_leave * 100:.1f}% peluang pindah · Threshold {threshold * 100:.0f}%)</div>
                    <p class="result-sub">{rekom}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_chart, col_notes = st.columns([3, 2])
            with col_chart:
                df_prob = pd.DataFrame([
                    {"Kategori": "Tidak Ingin Pindah Kerja", "Probabilitas": round(p_stay * 100, 2), "Warna": "#10B981"},
                    {
                        "Kategori": "Ingin Pindah Kerja",
                        "Probabilitas": round(p_leave * 100, 2),
                        "Warna": "#EF4444" if p_leave >= 0.70 else ("#F59E0B" if p_leave >= threshold else "#4F46E5"),
                    },
                ])
                chart_prob = (
                    alt.Chart(df_prob)
                    .mark_bar(cornerRadiusEnd=8, height=34)
                    .encode(
                        x=alt.X("Probabilitas:Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
                        y=alt.Y("Kategori:N", sort=None, title=None),
                        color=alt.Color("Warna:N", scale=None, legend=None),
                        tooltip=["Kategori:N", alt.Tooltip("Probabilitas:Q", format=".2f")],
                    )
                    .properties(height=165, title="Distribusi Probabilitas Prediksi")
                )
                text_prob = chart_prob.mark_text(align="left", dx=6, fontWeight="bold", color="#0F172A").encode(
                    text=alt.Text("Probabilitas:Q", format=".1f")
                )
                st.altair_chart(chart_prob + text_prob, width="stretch")

            with col_notes:
                st.markdown("**🔍 Sinyal Faktor Utama dari Input Anda**")
                linkedin = str(input_data.get("akses_lamaran_linkedin", "")).lower()
                kepuasan = float(input_data.get("skor_kepuasan_kerja", 69.3))
                gaji_naik = float(input_data.get("persentase_kenaikan_gaji", 11.35))
                ipk = float(input_data.get("indeks_pembangunan_kota", 0.91))
                gaji_juta = float(input_data.get("estimasi_gaji_bulanan_juta", 17.99))
                pengalaman = float(input_data.get("lama_pengalaman_thn", 9.0))

                catatan = []
                if linkedin == "sering":
                    catatan.append("⚠️ Aktivitas lamaran LinkedIn **sering** — sinyal pencarian kerja tinggi.")
                elif linkedin == "kadang":
                    catatan.append("ℹ️ Aktivitas lamaran LinkedIn **kadang** — perlu diperhatikan.")
                else:
                    catatan.append("✅ Aktivitas lamaran LinkedIn **tidak pernah** — stabil.")

                if kepuasan < 50:
                    catatan.append(f"⚠️ Skor kepuasan kerja rendah (**{kepuasan:.1f}/100**).")
                elif kepuasan < 70:
                    catatan.append(f"ℹ️ Skor kepuasan kerja cukup (**{kepuasan:.1f}/100**).")
                else:
                    catatan.append(f"✅ Skor kepuasan kerja tinggi (**{kepuasan:.1f}/100**).")

                if gaji_naik < 5:
                    catatan.append(f"⚠️ Kenaikan gaji rendah (**{gaji_naik:.1f}%**).")
                else:
                    catatan.append(f"✅ Kenaikan gaji relatif baik (**{gaji_naik:.1f}%**).")

                if ipk < 0.7:
                    catatan.append(f"ℹ️ Indeks pembangunan kota relatif rendah (**{ipk:.3f}**).")
                else:
                    catatan.append(f"✅ Indeks pembangunan kota baik (**{ipk:.3f}**).")

                for item in catatan:
                    st.markdown(f'<div class="factor-chip">{item}</div>', unsafe_allow_html=True)

            # Tabel Evaluasi Faktor Kunci terhadap Benchmark Median Dataset
            st.markdown("##### 📋 Tabel Evaluasi Faktor Kunci Peserta vs Benchmark Dataset")
            tabel_sinyal = pd.DataFrame([
                {
                    "Faktor Kunci": "Aktivitas Lamaran LinkedIn",
                    "Nilai Input": linkedin.title(),
                    "Acuan Dataset": "Modus: Tidak Pernah",
                    "Status Sinyal": "🔴 Risiko Tinggi" if linkedin == "sering" else ("🟡 Sedang" if linkedin == "kadang" else "🟢 Stabil"),
                },
                {
                    "Faktor Kunci": "Skor Kepuasan Kerja",
                    "Nilai Input": f"{kepuasan:.1f} / 100",
                    "Acuan Dataset": f"Median: {feature_info['skor_kepuasan_kerja']['default']:.1f}",
                    "Status Sinyal": "🔴 Rendah" if kepuasan < 50 else ("🟡 Cukup" if kepuasan < 70 else "🟢 Tinggi"),
                },
                {
                    "Faktor Kunci": "Persentase Kenaikan Gaji",
                    "Nilai Input": f"{gaji_naik:.2f}%",
                    "Acuan Dataset": f"Median: {feature_info['persentase_kenaikan_gaji']['default']:.2f}%",
                    "Status Sinyal": "🔴 Rendah" if gaji_naik < 5 else ("🟡 Moderat" if gaji_naik < 11 else "🟢 Kompetitif"),
                },
                {
                    "Faktor Kunci": "Indeks Pembangunan Kota",
                    "Nilai Input": f"{ipk:.3f}",
                    "Acuan Dataset": f"Median: {feature_info['indeks_pembangunan_kota']['default']:.3f}",
                    "Status Sinyal": "🟡 Kota Berkembang" if ipk < 0.75 else "🟢 Kota Maju",
                },
                {
                    "Faktor Kunci": "Estimasi Gaji Bulanan",
                    "Nilai Input": f"Rp {gaji_juta:.2f} Juta",
                    "Acuan Dataset": f"Median: Rp {feature_info['estimasi_gaji_bulanan_juta']['default']:.2f} Juta",
                    "Status Sinyal": "🟡 Di Bawah Median" if gaji_juta < feature_info["estimasi_gaji_bulanan_juta"]["default"] else "🟢 Di Atas Median",
                },
                {
                    "Faktor Kunci": "Lama Pengalaman Kerja",
                    "Nilai Input": f"{int(pengalaman)} Tahun",
                    "Acuan Dataset": f"Median: {int(feature_info['lama_pengalaman_thn']['default'])} Tahun",
                    "Status Sinyal": "🟡 Junior" if pengalaman < 4 else "🟢 Berpengalaman",
                },
            ])
            st.dataframe(tabel_sinyal, width="stretch", hide_index=True)

            st.markdown("##### 🧾 Tabel Lengkap 24 Fitur yang Dianalisis")
            tabel_lengkap_input = pd.DataFrame([
                {
                    "No": idx + 1,
                    "Kelompok": FITUR_KE_GRUP.get(f, "Lainnya"),
                    "Fitur": LABEL_FITUR.get(f, f),
                    "Nama Kolom": f,
                    "Nilai Input": str(input_data[f]),
                }
                for idx, f in enumerate(features)
            ])
            st.dataframe(tabel_lengkap_input, width="stretch", hide_index=True, height=320)

        except Exception as error:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {error}")

# === TAB 2: PERFORMA & EVALUASI MODEL ===
with tab_perf:
    tampil_leak = mode_skenario == "Semua Skenario (9 Model)"
    df_comp = MODEL_COMPARISON if tampil_leak else MODEL_COMPARISON[~MODEL_COMPARISON["Leakage"]].copy()

    st.markdown(f"#### 1. Perbandingan Model ({mode_skenario})")
    domain_sken = [
        "Skenario 1 - Langsung (Leakage)",
        "Skenario 2 - Preprocessing",
        "Skenario 3 - Tuning",
    ]
    range_sken = ["#EF4444", "#0EA5E9", "#4F46E5"]
    if not tampil_leak:
        domain_sken = domain_sken[1:]
        range_sken = range_sken[1:]

    chart_comp = (
        alt.Chart(df_comp)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("Model:N", title="Kategori Model", axis=alt.Axis(labelAngle=0)),
            xOffset="Skenario:N",
            y=alt.Y("F1-Score:Q", scale=alt.Scale(domain=[0, 1]), title="F1-Score (Data Uji)"),
            color=alt.Color(
                "Skenario:N",
                scale=alt.Scale(domain=domain_sken, range=range_sken),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                "Skenario:N",
                "Model:N",
                alt.Tooltip("Accuracy:Q", format=".4f"),
                alt.Tooltip("Precision:Q", format=".4f"),
                alt.Tooltip("Recall:Q", format=".4f"),
                alt.Tooltip("F1-Score:Q", format=".4f"),
            ],
        )
        .properties(height=340)
    )
    st.altair_chart(chart_comp, width="stretch")

    st.caption(
        f"Skenario 1 berwarna merah memiliki F1 artifisial tinggi karena masih menyertakan `sudah_ajukan_resign` (target leakage). "
        f"Model terbaik yang valid dipilih dari skenario bebas target & duplicate leakage (`StratifiedGroupKFold`): "
        f"**{metadata['model_name']} (Random Forest) — {metadata['scenario']} (F1: {metrics.get('f1_score', 0):.4f})**."
    )

    st.markdown("##### 📊 Tabel Perbandingan Lengkap Metrik Model")
    df_comp_view = df_comp.copy()
    df_comp_view["Status Leakage"] = df_comp_view["Leakage"].map(
        lambda x: "⚠️ Mengandung Leakage" if x else "✅ Bebas Leakage"
    )
    st.dataframe(
        df_comp_view[["Skenario", "Model", "Status Leakage", "Accuracy", "Precision", "Recall", "F1-Score"]].style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1-Score": "{:.4f}",
        }).highlight_max(subset=["F1-Score"], color="#DCFCE7"),
        width="stretch",
        hide_index=True,
    )

    st.markdown("##### 📈 Tabel Dampak Preprocessing & Hyperparameter Tuning (Δ F1-Score)")
    tabel_dampak = pd.DataFrame([
        {
            "Kategori Model": "Konvensional (Logistic Regression)",
            "S1 - Langsung (Leakage)": 0.8128,
            "S2 - Preprocessing Bersih": 0.6405,
            "S3 - Hyperparameter Tuning": 0.6695,
            "Peningkatan Tuning (S3 - S2)": "+0.0290 (+2.90%)",
        },
        {
            "Kategori Model": "Bagging (Random Forest)",
            "S1 - Langsung (Leakage)": 0.7949,
            "S2 - Preprocessing Bersih": 0.6436,
            "S3 - Hyperparameter Tuning": 0.6788,
            "Peningkatan Tuning (S3 - S2)": "+0.0352 (+3.52%)",
        },
        {
            "Kategori Model": "Voting Classifier (Soft)",
            "S1 - Langsung (Leakage)": 0.7990,
            "S2 - Preprocessing Bersih": 0.6189,
            "S3 - Hyperparameter Tuning": 0.6718,
            "Peningkatan Tuning (S3 - S2)": "+0.0529 (+5.29%)",
        },
    ])
    st.dataframe(
        tabel_dampak.style.format({
            "S1 - Langsung (Leakage)": "{:.4f}",
            "S2 - Preprocessing Bersih": "{:.4f}",
            "S3 - Hyperparameter Tuning": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )

    if tampilkan_detail_tabel:
        st.divider()
        st.markdown("#### 2. Evaluasi Detail Model Terbaik (5.000 Data Uji)")
        col_cm, col_cr = st.columns([2, 3])
        with col_cm:
            cm_chart = (
                alt.Chart(CONFUSION_MATRIX_DF)
                .mark_rect(cornerRadius=6)
                .encode(
                    x=alt.X("Prediksi:N", title="Prediksi Model"),
                    y=alt.Y("Aktual:N", title="Kondisi Aktual"),
                    color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q", "Keterangan:N"],
                )
                .properties(height=250, title="Confusion Matrix Model Terbaik")
            )
            cm_text = (
                alt.Chart(CONFUSION_MATRIX_DF)
                .mark_text(fontSize=15, fontWeight="bold")
                .encode(
                    x="Prediksi:N",
                    y="Aktual:N",
                    text="Jumlah:Q",
                    color=alt.condition(alt.datum.Jumlah > 1500, alt.value("#FFFFFF"), alt.value("#0F172A")),
                )
            )
            st.altair_chart(cm_chart + cm_text, width="stretch")

        with col_cr:
            st.markdown("##### 📑 Classification Report (Data Uji)")
            st.dataframe(
                CLASSIFICATION_REPORT_DF.style.format({
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                }),
                width="stretch",
                hide_index=True,
            )
            st.markdown("##### ⚙️ Ringkasan Parameter Terbaik (StratifiedGroup 5-Fold CV)")
            st.dataframe(
                TUNING_SUMMARY_DF.style.format({"Best CV F1": "{:.4f}", "Test F1": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.markdown("#### 3. Top 10 Faktor Paling Berpengaruh (Permutation Importance)")
    col_fi_chart, col_fi_table = st.columns([3, 2])
    with col_fi_chart:
        chart_fi = (
            alt.Chart(FEATURE_IMPORTANCE)
            .mark_bar(cornerRadiusEnd=6, color="#4F46E5")
            .encode(
                x=alt.X("Importance:Q", title="Penurunan F1-Score saat fitur diacak"),
                y=alt.Y("Label:N", sort="-x", title=None),
                tooltip=[
                    "Label:N",
                    alt.Tooltip("Importance:Q", format=".5f"),
                    alt.Tooltip("Std:Q", format=".5f"),
                ],
            )
            .properties(height=360)
        )
        text_fi = chart_fi.mark_text(align="left", dx=5, color="#1E293B", fontWeight="bold").encode(
            text=alt.Text("Importance:Q", format=".4f")
        )
        st.altair_chart(chart_fi + text_fi, width="stretch")

    with col_fi_table:
        fi_table = FEATURE_IMPORTANCE.copy().reset_index(drop=True)
        fi_table.insert(0, "Rank", fi_table.index + 1)
        st.dataframe(
            fi_table[["Rank", "Label", "Importance", "Std"]].style.format({
                "Importance": "{:.5f}",
                "Std": "{:.5f}",
            }),
            width="stretch",
            hide_index=True,
            height=360,
        )

# === TAB 3: EKSPLORASI & AUDIT DATA ===
with tab_eda:
    st.markdown("#### Ringkasan Eksplorasi Data & Audit Kualitas Dataset")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Total Baris Mentah", "25.000", "27 Kolom Awal")
    e2.metric("Profil Fitur Unik", "19.158", "5.842 Profil Berulang")
    e3.metric("Total Missing Value", "33.183", "4.92% dari Seluruh Sel")
    e4.metric("Rasio Kelas Target", "2.99 : 1", "74.95% (0) vs 25.05% (1)")

    st.divider()
    col_t1, col_t2 = st.columns([2, 3])
    with col_t1:
        st.markdown("##### 🎯 Distribusi Target (`ingin_pindah_kerja`)")
        chart_target = (
            alt.Chart(TARGET_DIST_DF)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Kategori:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Jumlah Peserta:Q", title="Jumlah Peserta"),
                color=alt.Color("Kategori:N", scale=alt.Scale(range=["#0EA5E9", "#F97316"]), legend=None),
                tooltip=["Kategori:N", "Jumlah Peserta:Q", "Persentase (%):Q"],
            )
            .properties(height=230)
        )
        st.altair_chart(chart_target, width="stretch")
        st.dataframe(
            TARGET_DIST_DF.style.format({"Persentase (%)": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
        )

    with col_t2:
        st.markdown("##### 🧩 Tabel Missing Value per Kolom (16 Kolom)")
        st.dataframe(
            MISSING_DATA_DF.style.format({"Persentase (%)": "{:.2f}%"}),
            width="stretch",
            hide_index=True,
            height=385,
        )

    if tampilkan_detail_tabel:
        st.divider()
        st.markdown("##### 🛠️ Tabel Audit Anomali & Penanganan Kualitas Data (Soal 1 → Soal 3)")
        st.dataframe(ANOMALI_AUDIT_DF, width="stretch", hide_index=True)

# === TAB 4: METODOLOGI & DAFTAR FITUR ===
with tab_about:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🧹 Tahap Preprocessing Utama")
        st.markdown(
            """
            1. **Standardisasi teks & placeholder** (`tidak diisi`, `?`, `-`, `unknown`, spasi & kapitalisasi).
            2. **Perbaikan anomali data**:
               - `skor_kepuasan_kerja` dipertahankan pada skala `0–100`.
               - `indeks_pembangunan_kota` yang tergeser 10× (83 baris) dinormalisasi kembali ke `[0, 1]`.
               - `ukuran_perusahaan` `'Oct-49'` (1.935 baris) dikembalikan ke `'10-49'`.
               - `lama_pengalaman_thn` & `jeda_pindah_kerja_thn` dikonversi dari teks ke numerik.
               - `skor_tes_awal > 100` dan `jam_pelatihan` di luar `[0, 500]` ditandai sebagai `NaN`.
            3. **Feature Engineering**: memecah `kode_departemen_asal` (14.944 nilai unik) menjadi `departemen_asal` & `region_asal`.
            4. **Pencegahan Target & Duplicate Leakage**: menghapus `id_peserta`, `tanggal_daftar`, dan `sudah_ajukan_resign`, serta mengelompokkan profil identik dengan `StratifiedGroupKFold`.
            """
        )
    with col_b:
        st.markdown("#### 🏗️ Arsitektur Pipeline & Validasi")
        st.markdown(
            """
            - **Numerik (10 fitur):** `SimpleImputer(median)` → `PenangananOutlier(IQR 1.5)` → `RobustScaler()`
            - **Kategorikal (14 fitur):** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')`
            - **Classifier:** `RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=2, class_weight='balanced', random_state=42)`
            - **Validasi:** `StratifiedGroupKFold` 5-Fold CV + `GridSearchCV` (`scoring='f1'`)
            - **Pembagian Data:** 20.000 latih (`15.327` profil unik) · 5.000 uji (`3.831` profil unik)
            """
        )

    st.divider()
    st.markdown("#### 📚 Tabel Daftar 24 Fitur Bersih yang Digunakan Model")
    daftar_fitur_df = pd.DataFrame([
        {
            "No": idx + 1,
            "Nama Kolom": f,
            "Label Tampilan": LABEL_FITUR.get(f, f),
            "Kelompok": FITUR_KE_GRUP.get(f, "Lainnya"),
            "Tipe": "Numerik" if feature_info[f]["type"] == "numeric" else "Kategorikal",
            "Default (Median/Modus)": str(feature_info[f]["default"]),
            "Rentang / Jumlah Kategori": (
                f"[{feature_info[f]['min']:.3g}, {feature_info[f]['max']:.3g}]"
                if feature_info[f]["type"] == "numeric"
                else f"{len(feature_info[f].get('options', []))} kategori"
            ),
        }
        for idx, f in enumerate(features)
    ])
    st.dataframe(daftar_fitur_df, width="stretch", hide_index=True, height=400)

    st.info(
        "⚠️ **Catatan Penggunaan:** Hasil prediksi adalah estimasi statistik berbasis pola data historis, "
        "bukan keputusan pasti mengenai individu. Gunakan sebagai bahan pendukung evaluasi HR bersama wawancara langsung."
    )

st.divider()
st.caption(
    "Projek UAS Bengkod — Data Science · Model: Random Forest (Bagging) · Bebas Target & Duplicate Leakage · Streamlit & Altair"
)

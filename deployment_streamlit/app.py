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
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# CUSTOM CSS (TAMPILAN MODERN & RESPONSIF)
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }
    .hero-card {
        background: linear-gradient(135deg, #312E81 0%, #4F46E5 55%, #0EA5E9 100%);
        color: #FFFFFF;
        padding: 1.8rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(79, 70, 229, 0.22);
    }
    .hero-card h1 {
        color: #FFFFFF !important;
        margin: 0 0 0.4rem 0;
        font-size: 2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #E0E7FF;
        margin: 0 0 0.9rem 0;
        font-size: 1rem;
        line-height: 1.5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .badge {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.3);
        color: #FFFFFF;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.6rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.65rem;
        color: #0F172A;
        font-weight: 800;
        margin-top: 0.15rem;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #4F46E5;
        margin-top: 0.15rem;
        font-weight: 600;
    }
    .result-banner {
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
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
        font-size: 1.35rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .result-sub {
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.45;
    }
    .section-tag {
        font-size: 0.92rem;
        font-weight: 700;
        color: #334155;
        margin: 0.4rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #E2E8F0;
    }
    .factor-chip {
        background: #F1F5F9;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.88rem;
        color: #1E293B;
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
# DATA REFERENSI REAL DARI EKSPERIMEN SOAL 5 (UAS_Bengkod_mbeng.ipynb)
# ------------------------------------------------------------
MODEL_COMPARISON = pd.DataFrame([
    {"Skenario": "Skenario 1 - Langsung (Leakage)", "Model": "Konvensional", "Accuracy": 0.9280, "Precision": 0.8718, "Recall": 0.8356, "F1-Score": 0.8533, "Leakage": True},
    {"Skenario": "Skenario 1 - Langsung (Leakage)", "Model": "Bagging", "Accuracy": 0.9422, "Precision": 0.9390, "Recall": 0.8228, "F1-Score": 0.8771, "Leakage": True},
    {"Skenario": "Skenario 1 - Langsung (Leakage)", "Model": "Voting", "Accuracy": 0.9332, "Precision": 0.8845, "Recall": 0.8436, "F1-Score": 0.8636, "Leakage": True},
    {"Skenario": "Skenario 2 - Preprocessing", "Model": "Konvensional", "Accuracy": 0.8498, "Precision": 0.7520, "Recall": 0.5978, "F1-Score": 0.6661, "Leakage": False},
    {"Skenario": "Skenario 2 - Preprocessing", "Model": "Bagging", "Accuracy": 0.8986, "Precision": 0.8753, "Recall": 0.6943, "F1-Score": 0.7744, "Leakage": False},
    {"Skenario": "Skenario 2 - Preprocessing", "Model": "Voting", "Accuracy": 0.8748, "Precision": 0.7927, "Recall": 0.6776, "F1-Score": 0.7306, "Leakage": False},
    {"Skenario": "Skenario 3 - Tuning", "Model": "Konvensional", "Accuracy": 0.8100, "Precision": 0.5914, "Recall": 0.7821, "F1-Score": 0.6735, "Leakage": False},
    {"Skenario": "Skenario 3 - Tuning", "Model": "Bagging (Terbaik)", "Accuracy": 0.8982, "Precision": 0.8110, "Recall": 0.7741, "F1-Score": 0.7922, "Leakage": False},
    {"Skenario": "Skenario 3 - Tuning", "Model": "Voting", "Accuracy": 0.8820, "Precision": 0.7676, "Recall": 0.7590, "F1-Score": 0.7632, "Leakage": False},
])

FEATURE_IMPORTANCE = pd.DataFrame([
    {"Fitur": "akses_lamaran_linkedin", "Label": "Akses Lamaran LinkedIn", "Importance": 0.19698, "Std": 0.00644},
    {"Fitur": "skor_kepuasan_kerja", "Label": "Skor Kepuasan Kerja", "Importance": 0.09532, "Std": 0.00132},
    {"Fitur": "ukuran_perusahaan", "Label": "Ukuran Perusahaan", "Importance": 0.04761, "Std": 0.00834},
    {"Fitur": "persentase_kenaikan_gaji", "Label": "Persentase Kenaikan Gaji", "Importance": 0.03762, "Std": 0.00310},
    {"Fitur": "indeks_pembangunan_kota", "Label": "Indeks Pembangunan Kota", "Importance": 0.03113, "Std": 0.00568},
    {"Fitur": "kode_kota", "Label": "Kode Kota", "Importance": 0.02945, "Std": 0.00543},
    {"Fitur": "status_kuliah", "Label": "Status Kuliah", "Importance": 0.01670, "Std": 0.00190},
    {"Fitur": "pengalaman_relevan", "Label": "Pengalaman Relevan", "Importance": 0.01130, "Std": 0.00147},
    {"Fitur": "pendidikan", "Label": "Pendidikan", "Importance": 0.00785, "Std": 0.00154},
    {"Fitur": "estimasi_gaji_bulanan_juta", "Label": "Estimasi Gaji Bulanan", "Importance": 0.00327, "Std": 0.00325},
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

# Preset profil demo terverifikasi langsung terhadap model_terbaik.joblib
PRESET_DEFAULT = {k: v["default"] for k, v in feature_info.items()}
PRESETS = {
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


# Inisialisasi default state sekali saja
if "preset_initialized" not in st.session_state:
    apply_preset("low")
    st.session_state["preset_label"] = "default"
    st.session_state["preset_initialized"] = True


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
# SIDEBAR (PRESET DEMO & INFORMASI)
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚡ Contoh Profil Demo")
    st.caption("Klik tombol di bawah untuk mengisi form otomatis saat demo/presentasi:")

    if st.button("🟢 Profil Risiko Rendah (~4%)", width="stretch"):
        apply_preset("low")
        st.rerun()
    if st.button("🟡 Profil Risiko Sedang (~58%)", width="stretch"):
        apply_preset("mid")
        st.rerun()
    if st.button("🔴 Profil Risiko Tinggi (~89%)", width="stretch"):
        apply_preset("high")
        st.rerun()

    st.divider()
    st.markdown("### 📌 Ringkasan Proyek")
    st.markdown(
        f"""
        - **Model:** {metadata['model_name']} (Random Forest)
        - **Skenario:** {metadata['scenario']}
        - **Jumlah Fitur:** {len(features)} fitur bersih
        - **Dataset:** 25.000 peserta
        - **Status Leakage:** Bebas (`sudah_ajukan_resign` dihapus)
        """
    )
    st.divider()
    st.caption("UAS Bengkel Koding — Data Science")


# ------------------------------------------------------------
# HERO HEADER & KPI CARDS
# ------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
        <h1>📊 Prediksi Keinginan Pindah Kerja</h1>
        <p>
            Dashboard interaktif berbasis Machine Learning untuk memperkirakan risiko peserta
            berpindah kerja beserta visualisasi probabilitas, performa model, dan faktor pendorong utama.
        </p>
        <div class="badge-row">
            <span class="badge">🌲 Random Forest ({metadata['model_name']})</span>
            <span class="badge">⚙️ {metadata['scenario']}</span>
            <span class="badge">🛡️ Bebas Target Leakage</span>
            <span class="badge">🧪 25.000 Data · 24 Fitur Bersih</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
kpi_items = [
    (c1, "Model Terbaik", "Random Forest", f"{metadata['model_name']} · Tuned"),
    (c2, "F1-Score (Test)", f"{metrics.get('f1_score', 0) * 100:.2f}%", "Metrik Utama Evaluasi"),
    (c3, "Accuracy (Test)", f"{metrics.get('accuracy', 0) * 100:.2f}%", "5.000 Data Uji"),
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
tab_pred, tab_perf, tab_about = st.tabs([
    "🔮 Prediksi Peserta",
    "📈 Performa & Faktor Penting",
    "ℹ️ Tentang Model",
])

# === TAB 1: PREDIKSI ===
with tab_pred:
    st.markdown("#### Lengkapi Data Peserta")
    st.caption(
        "Atur nilai di bawah (atau pilih **Contoh Profil Demo** di sidebar kiri), lalu klik **Analisis & Prediksi**."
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

        # Fallback jika ada fitur di metadata yang belum masuk grup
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
        data_baru = pd.DataFrame([input_data], columns=features)

        try:
            hasil = int(model.predict(data_baru)[0])
            proba = model.predict_proba(data_baru)[0] if hasattr(model, "predict_proba") else None
            kelas = list(model.classes_) if hasattr(model, "classes_") else [0, 1]

            p_stay = float(proba[kelas.index(0)]) if proba is not None and 0 in kelas else (1.0 - float(hasil))
            p_leave = float(proba[kelas.index(1)]) if proba is not None and 1 in kelas else float(hasil)

            if p_leave >= 0.70:
                css_cls = "result-high"
                judul = "🔴 Risiko Tinggi — Ingin Pindah Kerja"
                rekom = (
                    "Peserta menunjukkan sinyal kuat ingin berpindah kerja. "
                    "Disarankan segera dilakukan diskusi 1-on-1, evaluasi kompensasi/beban kerja, dan rencana pengembangan karier."
                )
            elif p_leave >= 0.40:
                css_cls = "result-mid"
                judul = "🟡 Risiko Sedang — Perlu Pemantauan"
                rekom = (
                    "Terdapat potensi sedang untuk berpindah kerja. "
                    "Tinjau kepuasan kerja, peluang kenaikan gaji, dan keterlibatan peserta dalam tim secara berkala."
                )
            else:
                css_cls = "result-low"
                judul = "🟢 Risiko Rendah — Cenderung Bertahan"
                rekom = (
                    "Peserta diprediksi tidak ingin pindah kerja saat ini. "
                    "Pertahankan lingkungan kerja positif, apresiasi kinerja, dan kesempatan belajar yang relevan."
                )

            st.markdown(
                f"""
                <div class="result-banner {css_cls}">
                    <div class="result-title">{judul} &nbsp;({p_leave * 100:.1f}% peluang pindah)</div>
                    <p class="result-sub">{rekom}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_chart, col_notes = st.columns([3, 2])
            with col_chart:
                df_prob = pd.DataFrame([
                    {"Kategori": "Tidak Ingin Pindah Kerja", "Probabilitas": round(p_stay * 100, 2), "Warna": "#10B981"},
                    {"Kategori": "Ingin Pindah Kerja", "Probabilitas": round(p_leave * 100, 2), "Warna": "#EF4444" if p_leave >= 0.70 else ("#F59E0B" if p_leave >= 0.40 else "#4F46E5")},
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
                    .properties(height=160, title="Distribusi Probabilitas Prediksi")
                )
                text_prob = chart_prob.mark_text(align="left", dx=6, fontWeight="bold", color="#0F172A").encode(
                    text=alt.Text("Probabilitas:Q", format=".1f")
                )
                st.altair_chart(chart_prob + text_prob, width="stretch")

            with col_notes:
                st.markdown("**🔍 Sinyal Faktor Utama dari Input Anda**")
                catatan = []
                linkedin = str(input_data.get("akses_lamaran_linkedin", "")).lower()
                if linkedin == "sering":
                    catatan.append("⚠️ Aktivitas lamaran LinkedIn **sering** — sinyal pencarian kerja tinggi.")
                elif linkedin == "kadang":
                    catatan.append("ℹ️ Aktivitas lamaran LinkedIn **kadang** — perlu diperhatikan.")
                else:
                    catatan.append("✅ Aktivitas lamaran LinkedIn **tidak pernah** — stabil.")

                kepuasan = float(input_data.get("skor_kepuasan_kerja", 65))
                if kepuasan < 50:
                    catatan.append(f"⚠️ Skor kepuasan kerja rendah (**{kepuasan:.1f}/100**).")
                elif kepuasan < 70:
                    catatan.append(f"ℹ️ Skor kepuasan kerja cukup (**{kepuasan:.1f}/100**).")
                else:
                    catatan.append(f"✅ Skor kepuasan kerja tinggi (**{kepuasan:.1f}/100**).")

                gaji_naik = float(input_data.get("persentase_kenaikan_gaji", 10))
                if gaji_naik < 5:
                    catatan.append(f"⚠️ Kenaikan gaji rendah (**{gaji_naik:.1f}%**).")
                else:
                    catatan.append(f"✅ Kenaikan gaji relatif baik (**{gaji_naik:.1f}%**).")

                ipk = float(input_data.get("indeks_pembangunan_kota", 0.8))
                if ipk < 0.7:
                    catatan.append(f"ℹ️ Indeks pembangunan kota relatif rendah (**{ipk:.3f}**).")
                else:
                    catatan.append(f"✅ Indeks pembangunan kota baik (**{ipk:.3f}**).")

                for item in catatan:
                    st.markdown(f'<div class="factor-chip">{item}</div>', unsafe_allow_html=True)

            with st.expander("📋 Lihat seluruh data peserta yang dimasukkan"):
                df_tampil = data_baru.rename(columns=LABEL_FITUR)
                st.dataframe(df_tampil, width="stretch")

        except Exception as error:
            st.error(f"Terjadi kesalahan saat melakukan prediksi: {error}")

# === TAB 2: PERFORMA & FAKTOR PENTING ===
with tab_perf:
    st.markdown("#### Perbandingan 9 Model (3 Kategori × 3 Skenario)")
    tampil_leak = st.checkbox(
        "Tampilkan Skenario 1 - Langsung (mengandung target leakage `sudah_ajukan_resign`)",
        value=True,
    )

    df_comp = MODEL_COMPARISON if tampil_leak else MODEL_COMPARISON[~MODEL_COMPARISON["Leakage"]]

    chart_comp = (
        alt.Chart(df_comp)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("Model:N", title="Kategori Model", axis=alt.Axis(labelAngle=0)),
            xOffset="Skenario:N",
            y=alt.Y("F1-Score:Q", scale=alt.Scale(domain=[0, 1]), title="F1-Score (Data Uji)"),
            color=alt.Color(
                "Skenario:N",
                scale=alt.Scale(
                    domain=[
                        "Skenario 1 - Langsung (Leakage)",
                        "Skenario 2 - Preprocessing",
                        "Skenario 3 - Tuning",
                    ],
                    range=["#EF4444", "#0EA5E9", "#4F46E5"],
                ),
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
        .properties(height=360)
    )
    st.altair_chart(chart_comp, width="stretch")

    st.caption(
        "Skenario 1 berwarna merah memiliki F1 artifisial tinggi karena masih menyertakan fitur "
        "`sudah_ajukan_resign` (target leakage). Model terbaik yang valid dipilih dari skenario bebas leakage: "
        "**Bagging (Random Forest) — Skenario 3 Tuning (F1: 0.7922)**."
    )

    with st.expander("Lihat tabel metrik lengkap 9 model"):
        st.dataframe(
            df_comp.drop(columns=["Leakage"]).style.format({
                "Accuracy": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
            }),
            width="stretch",
        )

    st.divider()
    st.markdown("#### Top 10 Faktor Paling Berpengaruh (Permutation Importance)")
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

# === TAB 3: TENTANG MODEL ===
with tab_about:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🧹 Tahap Preprocessing Utama")
        st.markdown(
            """
            1. **Standardisasi teks & placeholder** (termasuk `tidak diisi`, `?`, `-`, `unknown`).
            2. **Perbaikan anomali data**:
               - `skor_kepuasan_kerja` dipertahankan pada skala `0–100`.
               - `indeks_pembangunan_kota` yang tergeser 10× (83 baris) dinormalisasi kembali ke `[0, 1]`.
               - `ukuran_perusahaan` `'Oct-49'` dikembalikan ke `'10-49'`.
               - `lama_pengalaman_thn` & `jeda_pindah_kerja_thn` dikonversi dari teks ke numerik.
               - `skor_tes_awal > 100` dan `jam_pelatihan` di luar `[0, 500]` ditandai sebagai `NaN`.
            3. **Feature Engineering**: memecah `kode_departemen_asal` (14.944 nilai unik) menjadi `departemen_asal` & `region_asal`.
            4. **Pencegahan Leakage**: menghapus `id_peserta`, `tanggal_daftar`, dan `sudah_ajukan_resign`.
            """
        )
    with col_b:
        st.markdown("#### 🏗️ Arsitektur Pipeline Model")
        st.markdown(
            """
            - **Numerik:** `SimpleImputer(median)` → `PenangananOutlier(IQR 1.5)` → `RobustScaler()`
            - **Kategorikal:** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown='ignore')`
            - **Classifier:** `RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)`
            - **Validasi:** Stratified 5-Fold CV + `RandomizedSearchCV` (`scoring='f1'`)
            - **Data Uji:** 5.000 baris terstratifikasi (20% dari 25.000 data)
            """
        )

    st.info(
        "⚠️ **Catatan Penggunaan:** Hasil prediksi adalah estimasi statistik berbasis pola data historis, "
        "bukan keputusan pasti mengenai individu. Gunakan sebagai bahan pendukung evaluasi HR bersama wawancara langsung."
    )

st.divider()
st.caption("Proyek UAS Bengkel Koding — Data Science · Model: Random Forest (Bebas Leakage) · Dibangun dengan Streamlit & Altair")

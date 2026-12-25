import json
import sys
from pathlib import Path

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
)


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

st.title("📊 Prediksi Keinginan Pindah Kerja")
st.write(
    "Aplikasi ini memprediksi kemungkinan seorang peserta ingin pindah kerja "
    "berdasarkan karakteristik demografis, pengalaman, pendidikan, dan faktor pekerjaan."
)

metrics = metadata.get("metrics", {})
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Model", metadata["model_name"])
col_m2.metric("F1-Score (Test)", f"{metrics.get('f1_score', 0) * 100:.2f}%")
col_m3.metric("Accuracy (Test)", f"{metrics.get('accuracy', 0) * 100:.2f}%")
col_m4.metric("Recall (Test)", f"{metrics.get('recall', 0) * 100:.2f}%")

st.caption(f"Skenario pelatihan: **{metadata['scenario']}** (bebas target leakage)")
st.divider()

st.subheader("Masukkan Data Peserta")
feature_info = metadata["feature_info"]
input_data = {}

with st.form("form_prediksi"):
    kolom_tampilan = st.columns(2)

    for index, fitur in enumerate(metadata["features"]):
        info = feature_info[fitur]
        label = fitur.replace("_", " ").title()
        kolom = kolom_tampilan[index % 2]

        with kolom:
            if info["type"] == "numeric":
                minimum = float(info["min"])
                maksimum = float(info["max"])
                default = float(info["default"])
                if minimum > maksimum:
                    minimum, maksimum = maksimum, minimum

                if info.get("is_int", False):
                    input_data[fitur] = st.number_input(
                        label,
                        min_value=int(minimum),
                        max_value=int(maksimum),
                        value=int(min(max(round(default), minimum), maksimum)),
                        step=1,
                        key=fitur,
                    )
                else:
                    input_data[fitur] = st.number_input(
                        label,
                        min_value=minimum,
                        max_value=maksimum,
                        value=float(min(max(default, minimum), maksimum)),
                        key=fitur,
                    )

            elif info["type"] == "categorical":
                options = info["options"]
                default = info["default"]
                index_default = options.index(default) if default in options else 0
                input_data[fitur] = st.selectbox(
                    label,
                    options=options,
                    index=index_default,
                    key=fitur,
                )

            else:
                input_data[fitur] = st.text_input(
                    label,
                    value=info.get("default", ""),
                    key=fitur,
                )

    tombol_prediksi = st.form_submit_button(
        "Prediksi Keinginan Pindah Kerja",
        use_container_width=True,
    )

if tombol_prediksi:
    data_baru = pd.DataFrame([input_data], columns=metadata["features"])

    try:
        hasil = int(model.predict(data_baru)[0])
        st.divider()
        st.subheader("Hasil Prediksi")

        if hasil == 1:
            st.warning("Hasil prediksi: Peserta diprediksi **ingin pindah kerja**.")
        else:
            st.success("Hasil prediksi: Peserta diprediksi **tidak ingin pindah kerja**.")

        if hasattr(model, "predict_proba"):
            probabilitas = model.predict_proba(data_baru)[0]
            kelas = list(model.classes_)
            st.write("### Probabilitas Prediksi")
            for label_kelas, nilai in zip(kelas, probabilitas):
                teks_kelas = (
                    "Tidak ingin pindah kerja" if int(label_kelas) == 0 else "Ingin pindah kerja"
                )
                st.write(f"{teks_kelas}: **{nilai * 100:.2f}%**")
                st.progress(float(nilai))

        with st.expander("Lihat data yang dimasukkan"):
            st.dataframe(data_baru, use_container_width=True)

        st.caption(
            "Hasil merupakan prediksi model machine learning, bukan keputusan pasti "
            "mengenai kondisi peserta."
        )
    except Exception as error:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {error}")

st.divider()
with st.expander("Tentang Aplikasi"):
    st.write(
        "Aplikasi ini menggunakan Pipeline scikit-learn lengkap "
        "(imputasi, penanganan outlier IQR, RobustScaler, OneHotEncoder, dan classifier) "
        "yang dilatih tanpa fitur target leakage (`sudah_ajukan_resign`)."
    )
st.caption("Proyek UAS Bengkel Koding - Data Science")

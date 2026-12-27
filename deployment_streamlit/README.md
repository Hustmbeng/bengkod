# Aplikasi Prediksi Keinginan Pindah Kerja

Proyek UAS Bengkel Koding - Data Science.

## Model Terbaik (Bebas Target & Duplicate Leakage)
- **Model**: Bagging (Random Forest terregulasi, `max_depth=12`, `min_samples_leaf=2`, `class_weight="balanced"`)
- **Skenario**: Skenario 3 - Tuning (`StratifiedGroupKFold`)
- **Accuracy**: 0.8164
- **Precision**: 0.6044
- **Recall**: 0.7741
- **F1-Score**: 0.6788

Target prediksi: `ingin_pindah_kerja` (`0` = Tidak ingin pindah kerja, `1` = Ingin pindah kerja).

## Cara Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## File Proyek
- `app.py`: aplikasi Streamlit interaktif
- `preprocessing_utils.py`: custom transformer (`PenangananOutlier`) untuk memuat pipeline
- `model_terbaik.joblib`: pipeline model lengkap
- `metadata.json`: metadata fitur, metrik, perbandingan 9 model, & feature importance
- `requirements.txt`: daftar dependensi

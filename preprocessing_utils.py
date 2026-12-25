"""Utilitas preprocessing bersama untuk notebook dan aplikasi Streamlit.

Disimpan di modul terpisah agar class custom (mis. PenangananOutlier)
dapat di-unpickle dengan aman oleh joblib di luar __main__ (mis. app.py).
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class PenangananOutlier(BaseEstimator, TransformerMixin):
    """Membatasi (clip) outlier numerik menggunakan batas IQR data latih."""

    def __init__(self, faktor=1.5):
        self.faktor = faktor

    def fit(self, X, y=None):
        X_arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X_arr, 25, axis=0)
        q3 = np.nanpercentile(X_arr, 75, axis=0)
        iqr = q3 - q1

        self.batas_bawah_ = q1 - self.faktor * iqr
        self.batas_atas_ = q3 + self.faktor * iqr
        return self

    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return np.clip(X_arr, self.batas_bawah_, self.batas_atas_)

# Prediksi Harga Rumah Jabodetabek — Data Science & Streamlit App

<!-- Setelah deploy di Streamlit Community Cloud, ganti URL di bawah dengan link app lu -->
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/)

> **Live Demo:** [Klik di sini untuk mencoba aplikasi Streamlit](https://share.streamlit.io/) *(ganti dengan URL `*.streamlit.app` setelah deploy)*

Proyek *end-to-end data science* untuk memprediksi harga pasar wajar rumah tinggal di wilayah **Jabodetabek** (Jakarta, Bogor, Depok, Tangerang, Bekasi), lengkap dengan rentang harga wajar, simulasi perubahan luas, daftar properti pembanding nyata, dan peta riset pasar interaktif berbasis **Streamlit**.

### Highlight Teknis
- **Data Quality Audit & Cleaning Bertahap**: Membersihkan duplikat repost agen, spasi berlebih pada nama kota, nilai kategori yang tertukar, listing non-rumah (*kost*, *oper kredit*), dan koordinat di luar Jabodetabek (3.553 baris -> **2.758 properti unik**).
- **Feature Engineering Domain Properti**: Transformasi logaritma luas (`log_land`, `log_building`), rasio bangunan terhadap tanah, ekstraksi daya listrik (VA), jarak ke pusat Jakarta (Monas), serta pengelompokan kecamatan (`district_group`).
- **Pipeline Machine Learning**: Membandingkan `Ridge Regression`, `Random Forest`, dan `Gradient Boosting` menggunakan `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) dengan target skala `np.log1p(price_in_rp)`.
- **Aplikasi Web Interaktif**: Kalkulator valuasi properti + rentang kewajaran harga + simulasi sensitivitas + properti pembanding nyata + peta riset pasar Jabodetabek.

---

## Ringkasan Performa Model

- **Model Terbaik**: `Gradient Boosting Regressor`
- **Evaluasi Data Uji (Holdout Test Set)**:
  - **$R^2$ (Skala Rupiah)**: `0.8808`
  - **$R^2$ (Log-Scale)**: `0.9284`
  - **MAE**: `Rp 761.6 Juta`
  - **Median Absolute Error (MedAE)**: `Rp 204.7 Juta`
  - **MAPE**: `23.01%`

---

## Struktur Proyek

```text
├── Dataset/
│   └── jabodetabek_house_price.csv   # Dataset mentah listing rumah Jabodetabek
├── data/
│   └── jabodetabek_cleaned.csv       # Dataset bersih hasil notebook
├── models/
│   ├── house_price_model.joblib      # Model Pipeline terlatih (Gradient Boosting)
│   └── model_metadata.json           # Metrik evaluasi, feature importance, & daftar kawasan
├── prediksi.ipynb                    # Notebook step-by-step lengkap (CRISP-DM)
├── app.py                            # Aplikasi web Streamlit
├── requirements.txt                  # Daftar dependensi Python
└── .gitignore
```

---

## Cara Menjalankan Secara Lokal

1. **Install dependensi**:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Opsional)* **Jalankan ulang notebook** jika ingin melatih ulang model:
   Buka dan jalankan seluruh sel di `prediksi.ipynb`.
3. **Jalankan aplikasi Streamlit**:
   ```bash
   python -m streamlit run app.py
   ```
   Buka browser pada URL yang muncul (default `http://localhost:8501`).

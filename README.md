# Prediksi Harga Rumah Jabodetabek — End-to-End Data Science & Streamlit App

Proyek *end-to-end data science* untuk mengestimasi harga pasar wajar properti residensial di wilayah **Jabodetabek** (Jakarta, Bogor, Depok, Tangerang, Bekasi), lengkap dengan rentang estimasi (*prediction interval* P15–P85), pencarian properti pembanding (*comparable properties*), dan dashboard riset pasar interaktif berbasis **Streamlit**.

---

## Ringkasan Performa Model

- **Model Produksi**: `Voting Ensemble (GradientBoosting + ExtraTrees + HistGradientBoosting)` dengan target tertransformasi `log1p(price_in_rp)` melalui `TransformedTargetRegressor` dalam *pipeline* bebas kebocoran data (*zero data leakage*).
- **Dataset**: `Dataset/jabodetabek_house_price.csv` (3.553 baris mentah -> **2.758 properti residensial unik** setelah deduplikasi repost agen, filter koordinat Jabodetabek, dan penghapusan listing non-residen seperti *kost* dan *oper kredit*).
- **Evaluasi Holdout Test Set**:
  - **$R^2$ (Skala Rupiah)**: `0.9075`
  - **$R^2$ (Log-Scale)**: `0.9378`
  - **MAE**: `Rp 667.0 Juta`
  - **Median Absolute Error (MedAE)**: `Rp 209.7 Juta`
  - **MAPE**: `21.12%`

---

## Struktur Proyek

```text
├── Dataset/
│   └── jabodetabek_house_price.csv   # Dataset mentah listing rumah Jabodetabek
├── data/
│   └── jabodetabek_cleaned.csv       # Dataset bersih hasil pipeline notebook
├── models/
│   ├── house_price_model.joblib      # Model utama (Voting Ensemble)
│   ├── quantile_low_model.joblib     # Model kuantil P15 (batas bawah)
│   ├── quantile_high_model.joblib    # Model kuantil P85 (batas atas)
│   └── model_metadata.json           # Metrik evaluasi, feature importance, & lookup kawasan
├── src/
│   ├── __init__.py
│   └── features.py                   # Modul shared cleaning & feature engineering
├── prediksi.ipynb                    # Notebook analisis lengkap (CRISP-DM)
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
2. *(Opsional)* **Jalankan ulang notebook** jika ingin melatih ulang model dari awal:
   Buka dan jalankan seluruh sel di `prediksi.ipynb`.
3. **Jalankan aplikasi Streamlit**:
   ```bash
   python -m streamlit run app.py
   ```
   Buka browser pada URL yang muncul (default `http://localhost:8501`).

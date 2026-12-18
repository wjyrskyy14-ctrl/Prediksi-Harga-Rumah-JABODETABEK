"""
Feature Engineering & Data Cleaning Module for Jabodetabek House Price Prediction.

Modul ini memisahkan logika pembersihan data dan rekayasa fitur (feature engineering)
agar bisa dipakai secara konsisten oleh notebook eksperimen (`prediksi.ipynb`) maupun
aplikasi produksi (`app.py`). Ini mencegah *training-serving skew*.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Koordinat referensi pusat bisnis Jakarta (Monas & SCBD Sudirman)
MONAS_LAT, MONAS_LON = -6.175392, 106.827153
SCBD_LAT, SCBD_LON = -6.224600, 106.809700

# Kata kunci judul iklan yang bukan merupakan rumah tinggal standar
NON_RESIDENTIAL_PATTERN = (
    r"oper kredit|over kredit|take over|booking|dp\s|angsuran|"
    r"kost|kos-kosan|kosan|hotel|resort|pabrik|ruko|gudang|tanah kavling"
)

# Nilai kategori yang valid (untuk memfilter data yang salah kolom saat scraping)
VALID_CONDITIONS = ["baru", "bagus sekali", "bagus", "sudah renovasi", "butuh renovasi"]
VALID_FURNISHINGS = ["furnished", "semi furnished", "unfurnished"]

# Daftar fitur akhir yang masuk ke pipeline model
NUMERIC_FEATURES = [
    "land_size_m2",
    "building_size_m2",
    "log_land",
    "log_building",
    "bedrooms",
    "bathrooms",
    "floors",
    "total_parking",
    "electricity_va",
    "has_maid_area",
    "building_land_ratio",
    "facility_count",
    "lat",
    "long",
    "dist_to_monas_km",
    "dist_to_scbd_km",
]

CATEGORICAL_LOW = [
    "city",
    "certificate",
    "property_condition_clean",
    "furnishing_clean",
]

CATEGORICAL_HIGH = ["district"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_LOW + CATEGORICAL_HIGH


def haversine_km(
    lat1: pd.Series | np.ndarray | float,
    lon1: pd.Series | np.ndarray | float,
    lat2: float = MONAS_LAT,
    lon2: float = MONAS_LON,
) -> np.ndarray | float:
    """Menghitung jarak garis lurus (km) antara koordinat properti dan titik referensi."""
    earth_radius_km = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * earth_radius_km * np.arcsin(np.sqrt(a))


def clean_house_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Membersihkan dataset mentah rumah Jabodetabek secara sistematis dan terukur.

    Returns:
        (df_clean, audit_log): DataFrame bersih dan catatan jumlah baris di tiap tahap.
    """
    audit_log: dict[str, int] = {"01_raw_rows": len(df)}
    data = df.copy()

    # 1. Rapikan spasi berlebih pada kolom teks lokasi & kategori
    for col in ["city", "district", "certificate", "property_condition", "furnishing"]:
        if col in data.columns:
            data[col] = data[col].where(data[col].isna(), data[col].astype(str).str.strip())

    # 2. Hapus baris tanpa target harga atau tanpa luas tanah/bangunan
    data = data.dropna(subset=["price_in_rp", "land_size_m2", "building_size_m2"])
    audit_log["02_after_drop_critical_na"] = len(data)

    # 3. Hapus duplikat iklan (ads_id sama) & duplikat spesifikasi identik (repost agen berbeda)
    if "ads_id" in data.columns:
        non_null_ads = data["ads_id"].notna()
        dedup_ads = data[non_null_ads].drop_duplicates(subset=["ads_id"], keep="first")
        data = pd.concat([dedup_ads, data[~non_null_ads]], ignore_index=True)

    spec_cols = ["district", "price_in_rp", "land_size_m2", "building_size_m2", "bedrooms", "bathrooms"]
    data = data.drop_duplicates(subset=spec_cols, keep="first")
    audit_log["03_after_deduplication"] = len(data)

    # 4. Filter koordinat agar valid berada di wilayah Jabodetabek
    data = data[data["lat"].between(-7.0, -5.9) & data["long"].between(106.3, 107.3)]
    audit_log["04_after_geo_bounds"] = len(data)

    # 5. Keluarkan iklan non-rumah tinggal (kost, ruko, hotel, oper kredit/booking fee)
    if "title" in data.columns:
        title_lower = data["title"].fillna("").str.lower()
        data = data[~title_lower.str.contains(NON_RESIDENTIAL_PATTERN, regex=True)]
    audit_log["05_after_non_residential_filter"] = len(data)

    # 6. Terapkan batas kewajaran domain properti residensial (Rp 150 Juta - Rp 50 Miliar)
    data = data[data["price_in_rp"].between(1.5e8, 5.0e10)]
    data = data[
        data["land_size_m2"].between(20, 2000) & data["building_size_m2"].between(18, 1500)
    ]
    data = data[
        (data["bedrooms"].isna() | (data["bedrooms"].between(1, 15)))
        & (data["bathrooms"].isna() | (data["bathrooms"].between(1, 15)))
    ]
    data = data.reset_index(drop=True)
    audit_log["06_after_domain_sanity_bounds"] = len(data)

    return data, audit_log


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membentuk fitur turunan berbasis pengetahuan domain real estate.
    Aman dipanggil baik untuk batch training maupun single-row inference di Streamlit.
    """
    out = df.copy()

    # Pastikan string lokasi bersih
    for col in ["city", "district"]:
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    # Transformasi log untuk luas (hubungan luas & harga bersifat non-linear / diminishing return)
    out["log_land"] = np.log1p(out["land_size_m2"].astype(float))
    out["log_building"] = np.log1p(out["building_size_m2"].astype(float))

    # Rasio bangunan terhadap tanah (menggambarkan kepadatan / tingkat bangunan)
    out["building_land_ratio"] = (
        out["building_size_m2"].astype(float) / np.maximum(out["land_size_m2"].astype(float), 1.0)
    )

    # Jarak geospasial ke pusat ekonomi Jakarta (Monas & SCBD)
    out["dist_to_monas_km"] = haversine_km(out["lat"].astype(float), out["long"].astype(float), MONAS_LAT, MONAS_LON)
    out["dist_to_scbd_km"] = haversine_km(out["lat"].astype(float), out["long"].astype(float), SCBD_LAT, SCBD_LON)

    # Ekstrak angka daya listrik (misal "2200 mah" -> 2200.0; "lainnya mah" -> NaN)
    if "electricity_va" not in out.columns:
        out["electricity_va"] = (
            out["electricity"].astype(str).str.extract(r"(\d+)")[0].astype(float)
        )

    # Total kapasitas parkir (carport + garasi)
    carports = out["carports"].fillna(0) if "carports" in out.columns else 0
    garages = out["garages"].fillna(0) if "garages" in out.columns else 0
    out["total_parking"] = carports.astype(float) + garages.astype(float)

    # Indikator keberadaan area asisten rumah tangga (khas rumah menengah-atas Indonesia)
    if "has_maid_area" not in out.columns:
        maid_kt = out["maid_bedrooms"].fillna(0) if "maid_bedrooms" in out.columns else 0
        maid_km = out["maid_bathrooms"].fillna(0) if "maid_bathrooms" in out.columns else 0
        out["has_maid_area"] = ((maid_kt > 0) | (maid_km > 0)).astype(int)

    # Hitung jumlah fasilitas unik dari kolom teks facilities
    if "facility_count" not in out.columns:
        out["facility_count"] = (
            out["facilities"]
            .fillna("")
            .astype(str)
            .apply(lambda s: len({x.strip().lower() for x in s.split(",") if x.strip()}))
        )

    # Bersihkan kategori kondisi & furnishing dari nilai nyasar (misal "unfurnished" di property_condition)
    if "property_condition_clean" not in out.columns:
        cond_raw = out["property_condition"].astype(str).str.strip().str.lower()
        out["property_condition_clean"] = out["property_condition"].where(cond_raw.isin(VALID_CONDITIONS), np.nan)
    if "furnishing_clean" not in out.columns:
        furn_raw = out["furnishing"].astype(str).str.strip().str.lower()
        out["furnishing_clean"] = out["furnishing"].where(furn_raw.isin(VALID_FURNISHINGS), np.nan)

    # Sederhanakan kategori sertifikat langka ("hp - hak pakai" hanya 1 baris) ke "lainnya"
    if "certificate" in out.columns:
        cert = out["certificate"].where(out["certificate"].isna(), out["certificate"].astype(str).str.strip().str.lower())
        out["certificate"] = cert.replace({"hp - hak pakai": "lainnya (ppjb,girik,adat,dll)"})

    return out


def format_rupiah(value: float) -> str:
    """Format nominal Rupiah ke bentuk ringkas yang mudah dibaca (Miliar / Juta)."""
    if pd.isna(value):
        return "-"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1e9:
        return f"{sign}Rp {abs_val / 1e9:,.2f} Miliar"
    if abs_val >= 1e6:
        return f"{sign}Rp {abs_val / 1e6:,.1f} Juta"
    return f"{sign}Rp {abs_val:,.0f}"

"""
Aplikasi Streamlit: Valuasi Harga Rumah & Riset Pasar Properti Jabodetabek.

Menjalankan inferensi real-time menggunakan ensemble pipeline terlatih (`models/house_price_model.joblib`),
model rentang kuantil P15-P85, serta dataset bersih untuk pencarian properti pembanding dan riset pasar.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import MODEL_FEATURES, engineer_features, format_rupiah

# ------------------------------------------------------------------------------
# Konfigurasi Halaman & Gaya Visual
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Valuasi Properti Jabodetabek",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        color: #f8fafc;
        padding: 1.4rem 1.6rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .hero-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #93c5fd;
        margin-bottom: 0.25rem;
    }
    .hero-value {
        font-size: 2.05rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 0.45rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Loader Artefak dengan Caching
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model machine learning...")
def load_models():
    model = joblib.load("models/house_price_model.joblib")
    q_low = joblib.load("models/quantile_low_model.joblib")
    q_high = joblib.load("models/quantile_high_model.joblib")
    return model, q_low, q_high


@st.cache_data(show_spinner="Memuat data referensi pasar...")
def load_assets():
    with open("models/model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    df = pd.read_csv("data/jabodetabek_cleaned.csv")
    df["price_per_m2"] = df["price_in_rp"] / df["land_size_m2"]
    district_df = pd.DataFrame(metadata["district_lookup"])
    return metadata, df, district_df


def check_artifacts_exist() -> bool:
    required = [
        Path("models/house_price_model.joblib"),
        Path("models/quantile_low_model.joblib"),
        Path("models/quantile_high_model.joblib"),
        Path("models/model_metadata.json"),
        Path("data/jabodetabek_cleaned.csv"),
    ]
    return all(p.exists() for p in required)


if not check_artifacts_exist():
    st.error(
        "Artefak model belum ditemukan. Jalankan seluruh sel di `prediksi.ipynb` terlebih dahulu "
        "untuk menghasilkan folder `models/` dan `data/`."
    )
    st.stop()

model, q_low_model, q_high_model = load_models()
metadata, df_market, district_df = load_assets()
best_metrics = metadata["best_metrics"]


def predict_valuation(input_row: pd.DataFrame) -> tuple[float, float, float]:
    """Mengembalikan (estimasi_utama, batas_bawah_p15, batas_atas_p85) dalam Rupiah."""
    feat_df = engineer_features(input_row)[MODEL_FEATURES]
    pred = float(np.maximum(model.predict(feat_df)[0], 1.5e8))
    low = float(np.maximum(q_low_model.predict(feat_df)[0], 1.0e8))
    high = float(np.maximum(q_high_model.predict(feat_df)[0], pred))
    # Pastikan konsistensi urutan kuantil (quantile crossing guard)
    low = min(low, pred * 0.96)
    high = max(high, pred * 1.04)
    return pred, low, high


# ------------------------------------------------------------------------------
# Sidebar Ringkasan Proyek
# ------------------------------------------------------------------------------
with st.sidebar:
    st.title("🏠 Jabodetabek Realty AI")
    st.caption("Sistem Valuasi Harga Rumah & Riset Pasar Berbasis Data Science")
    st.divider()

    st.subheader("Performa Model Produksi")
    st.markdown(f"**Model:** `{metadata['best_model_name']}`")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("R² (Skala Rp)", f"{best_metrics['Test R2 (Rp)']:.3f}")
    col_s2.metric("R² (Log-Scale)", f"{best_metrics['Test R2 (Log)']:.3f}")
    col_s3, col_s4 = st.columns(2)
    col_s3.metric("Median Error", f"Rp {best_metrics['Test MedAE (Juta Rp)']:.0f} Jt")
    col_s4.metric("MAPE", f"{best_metrics['Test MAPE (%)']:.1f}%")

    st.divider()
    st.caption(
        f"Dilatih dari **{metadata['cleaned_rows']:,} properti unik** "
        f"(disaring dari {metadata['raw_rows']:,} listing mentah untuk mencegah kebocoran data)."
    )
    st.info(
        "Tip: Gunakan rentang estimasi **P15–P85** sebagai acuan negosiasi harga wajar, "
        "bukan hanya satu angka mutlak."
    )


# ------------------------------------------------------------------------------
# Header Utama & Navigasi Tab
# ------------------------------------------------------------------------------
st.title("Valuasi Harga Rumah & Intelijen Pasar Jabodetabek")
st.markdown(
    "Aplikasi ini mengubah model regresi *ensemble* dari notebook analisis menjadi alat bantu keputusan "
    "untuk **pembeli, penjual, maupun analis properti**."
)

tab_val, tab_market, tab_model = st.tabs(
    ["🧮 Kalkulator Valuasi Properti", "🗺️ Riset Pasar Jabodetabek", "🧠 Model Card & Metodologi"]
)


# ==============================================================================
# TAB 1: KALKULATOR VALUASI PROPERTI
# ==============================================================================
with tab_val:
    col_input, col_result = st.columns([1.05, 1.35], gap="large")

    with col_input:
        st.subheader("Spesifikasi Properti")

        cities = sorted(district_df["city"].unique().tolist())
        default_city_idx = cities.index("Jakarta Selatan") if "Jakarta Selatan" in cities else 0
        selected_city = st.selectbox("Kota / Kabupaten", cities, index=default_city_idx)

        city_districts = (
            district_df[district_df["city"] == selected_city]
            .sort_values("count", ascending=False)["district"]
            .tolist()
        )
        selected_district = st.selectbox("Kecamatan / Kawasan", city_districts)

        # Ambil koordinat median kecamatan secara otomatis agar user tidak perlu menebak lat/long
        dist_info = district_df[
            (district_df["city"] == selected_city) & (district_df["district"] == selected_district)
        ].iloc[0]

        c1, c2 = st.columns(2)
        land_size = c1.number_input("Luas Tanah (m²)", min_value=20, max_value=2000, value=120, step=5)
        building_size = c2.number_input("Luas Bangunan (m²)", min_value=18, max_value=1500, value=110, step=5)

        c3, c4, c5 = st.columns(3)
        bedrooms = c3.number_input("Kamar Tidur", min_value=1, max_value=15, value=3, step=1)
        bathrooms = c4.number_input("Kamar Mandi", min_value=1, max_value=15, value=2, step=1)
        floors = c5.number_input("Jumlah Lantai", min_value=1, max_value=5, value=2, step=1)

        c6, c7, c8 = st.columns(3)
        carports = c6.number_input("Carport", min_value=0, max_value=10, value=1, step=1)
        garages = c7.number_input("Garasi", min_value=0, max_value=10, value=0, step=1)
        electricity_va = c8.selectbox(
            "Daya Listrik (VA)",
            [900, 1300, 2200, 3500, 4400, 5500, 6600, 7700, 10600, 13200, 16500],
            index=2,
        )

        c9, c10 = st.columns(2)
        certificate = c9.selectbox(
            "Sertifikat",
            ["shm - sertifikat hak milik", "hgb - hak guna bangunan", "lainnya (ppjb,girik,adat,dll)"],
            index=0,
        )
        property_condition = c10.selectbox(
            "Kondisi Properti",
            ["baru", "bagus sekali", "bagus", "sudah renovasi", "butuh renovasi"],
            index=2,
        )

        c11, c12 = st.columns(2)
        furnishing = c11.selectbox(
            "Kondisi Perabotan",
            ["unfurnished", "semi furnished", "furnished"],
            index=0,
        )
        facility_count = c12.slider("Jumlah Fasilitas Cluster", min_value=0, max_value=12, value=3)

        has_maid = st.checkbox("Memiliki Kamar / Area ART (Asisten Rumah Tangga)", value=False)

        with st.expander("Koordinat GPS Opsional (Otomatis dari Pusat Kawasan)"):
            lat_val = st.number_input("Latitude", value=float(dist_info["median_lat"]), format="%.6f")
            long_val = st.number_input("Longitude", value=float(dist_info["median_long"]), format="%.6f")

    # Susun DataFrame 1 baris sesuai format fitur model
    user_input = pd.DataFrame(
        [
            {
                "city": selected_city,
                "district": selected_district,
                "land_size_m2": float(land_size),
                "building_size_m2": float(building_size),
                "bedrooms": float(bedrooms),
                "bathrooms": float(bathrooms),
                "floors": float(floors),
                "carports": float(carports),
                "garages": float(garages),
                "electricity_va": float(electricity_va),
                "has_maid_area": int(has_maid),
                "facility_count": int(facility_count),
                "certificate": certificate,
                "property_condition_clean": property_condition,
                "furnishing_clean": furnishing,
                "lat": float(lat_val),
                "long": float(long_val),
            }
        ]
    )

    pred_rp, low_rp, high_rp = predict_valuation(user_input)
    price_per_m2_land = pred_rp / land_size
    price_per_m2_build = pred_rp / building_size

    with col_result:
        st.subheader("Hasil Valuasi & Analisis Pembanding")

        st.markdown(
            f"""
            <div class="hero-card">
                <div class="hero-label">Estimasi Harga Pasar Wajar ({selected_district}, {selected_city})</div>
                <div class="hero-value">{format_rupiah(pred_rp)}</div>
                <div class="hero-sub">
                    Rentang Kewajaran Pasar (P15–P85): <strong>{format_rupiah(low_rp)}</strong> s.d.
                    <strong>{format_rupiah(high_rp)}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI Turunan & Benchmarking Kawasan
        dist_med_price = float(dist_info["median_price"])
        dist_med_m2 = float(dist_info["median_price_per_m2"])
        diff_m2_pct = ((price_per_m2_land - dist_med_m2) / dist_med_m2) * 100

        m1, m2, m3 = st.columns(3)
        m1.metric("Harga / m² Tanah", format_rupiah(price_per_m2_land), f"{diff_m2_pct:+.1f}% vs median kawasan")
        m2.metric("Harga / m² Bangunan", format_rupiah(price_per_m2_build))
        m3.metric(
            f"Median {selected_district}",
            format_rupiah(dist_med_price),
            f"{int(dist_info['count'])} listing acuan",
        )

        # Simulasi Sensitivitas (What-If Analysis)
        st.markdown("#### Simulasi Sensitivitas Luas Tanah & Bangunan")
        scale_factors = np.linspace(0.65, 1.45, 9)
        sim_rows = []
        for sf in scale_factors:
            row_land = user_input.copy()
            row_land["land_size_m2"] = max(20.0, float(land_size) * sf)
            p_land, _, _ = predict_valuation(row_land)

            row_build = user_input.copy()
            row_build["building_size_m2"] = max(18.0, float(building_size) * sf)
            p_build, _, _ = predict_valuation(row_build)

            sim_rows.append(
                {
                    "Perubahan Ukuran (%)": round((sf - 1.0) * 100),
                    "Ubah Luas Tanah (Miliar Rp)": p_land / 1e9,
                    "Ubah Luas Bangunan (Miliar Rp)": p_build / 1e9,
                }
            )
        sim_df = pd.DataFrame(sim_rows)
        fig_sim = go.Figure()
        fig_sim.add_trace(
            go.Scatter(
                x=sim_df["Perubahan Ukuran (%)"],
                y=sim_df["Ubah Luas Tanah (Miliar Rp)"],
                mode="lines+markers",
                name="Simulasi Luas Tanah",
                line=dict(color="#0284c7", width=3),
            )
        )
        fig_sim.add_trace(
            go.Scatter(
                x=sim_df["Perubahan Ukuran (%)"],
                y=sim_df["Ubah Luas Bangunan (Miliar Rp)"],
                mode="lines+markers",
                name="Simulasi Luas Bangunan",
                line=dict(color="#0d9488", width=3, dash="dash"),
            )
        )
        fig_sim.add_vline(x=0, line_dash="dot", line_color="gray")
        fig_sim.update_layout(
            height=270,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Perubahan Ukuran dari Spesifikasi Saat Ini (%)",
            yaxis_title="Estimasi Harga (Miliar Rp)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_sim, width="stretch")

    # Properti Pembanding Nyata (Comparable Properties / Comps)
    st.divider()
    st.subheader(f"Properti Pembanding Nyata di {selected_city}")
    comps_pool = df_market[df_market["district"] == selected_district].copy()
    scope_label = f"Kecamatan {selected_district}"
    if len(comps_pool) < 5:
        comps_pool = df_market[df_market["city"] == selected_city].copy()
        scope_label = f"Kota {selected_city}"

    # Hitung jarak kemiripan spesifikasi (normalized Euclidean distance)
    comps_pool["sim_score"] = (
        ((comps_pool["land_size_m2"] - land_size) / max(land_size, 1)) ** 2
        + ((comps_pool["building_size_m2"] - building_size) / max(building_size, 1)) ** 2
        + 0.25 * ((comps_pool["bedrooms"].fillna(bedrooms) - bedrooms) ** 2)
    )
    top_comps = comps_pool.sort_values("sim_score").head(6).copy()
    top_comps["Harga"] = top_comps["price_in_rp"].apply(format_rupiah)
    top_comps["Harga / m² Tanah"] = top_comps["price_per_m2"].apply(format_rupiah)

    st.caption(f"Menampilkan 6 rumah paling mirip secara spesifikasi di **{scope_label}**:")
    display_cols = [
        "district",
        "Harga",
        "Harga / m² Tanah",
        "land_size_m2",
        "building_size_m2",
        "bedrooms",
        "bathrooms",
        "property_condition_clean",
        "title",
    ]
    rename_map = {
        "district": "Kawasan",
        "land_size_m2": "LT (m²)",
        "building_size_m2": "LB (m²)",
        "bedrooms": "KT",
        "bathrooms": "KM",
        "property_condition_clean": "Kondisi",
        "title": "Judul Listing",
    }
    st.dataframe(
        top_comps[display_cols].rename(columns=rename_map),
        width="stretch",
        hide_index=True,
    )


# ==============================================================================
# TAB 2: RISET PASAR JABODETABEK
# ==============================================================================
with tab_market:
    st.subheader("Eksplorasi Harga & Sebaran Properti Jabodetabek")

    f1, f2, f3 = st.columns([1.4, 1, 1])
    all_cities = sorted(df_market["city"].unique().tolist())
    filter_cities = f1.multiselect("Filter Kota", all_cities, default=all_cities)
    max_budget_m = f2.slider("Batas Harga Maksimal (Miliar Rp)", min_value=0.5, max_value=50.0, value=15.0, step=0.5)
    min_land = f3.slider("Minimal Luas Tanah (m²)", min_value=20, max_value=500, value=40, step=10)

    filtered = df_market[
        (df_market["city"].isin(filter_cities))
        & (df_market["price_in_rp"] <= max_budget_m * 1e9)
        & (df_market["land_size_m2"] >= min_land)
    ].copy()

    if filtered.empty:
        st.warning("Tidak ada listing yang sesuai dengan kombinasi filter saat ini.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Jumlah Listing Sesuai", f"{len(filtered):,}")
        k2.metric("Median Harga", format_rupiah(filtered["price_in_rp"].median()))
        k3.metric("Median Harga / m² Tanah", format_rupiah(filtered["price_per_m2"].median()))
        k4.metric("Median Luas Tanah / Bangunan", f"{filtered['land_size_m2'].median():.0f} / {filtered['building_size_m2'].median():.0f} m²")

        # Peta Interaktif Harga/m2
        filtered["harga_miliar"] = filtered["price_in_rp"] / 1e9
        filtered["rp_m2_juta"] = filtered["price_per_m2"] / 1e6

        fig_map = px.scatter_map(
            filtered,
            lat="lat",
            lon="long",
            color="rp_m2_juta",
            size="land_size_m2",
            size_max=16,
            hover_name="district",
            hover_data={
                "city": True,
                "harga_miliar": ":.2f",
                "rp_m2_juta": ":.1f",
                "land_size_m2": True,
                "building_size_m2": True,
                "lat": False,
                "long": False,
            },
            color_continuous_scale="Turbo",
            range_color=[filtered["rp_m2_juta"].quantile(0.05), filtered["rp_m2_juta"].quantile(0.95)],
            zoom=9.3,
            center={"lat": -6.30, "lon": 106.80},
            map_style="carto-positron",
            labels={"rp_m2_juta": "Juta Rp/m²", "harga_miliar": "Harga (Miliar)"},
            title="Peta Sebaran Harga per m² Tanah di Jabodetabek",
        )
        fig_map.update_layout(height=470, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig_map, width="stretch")

        # Ranking Kecamatan Termahal vs Paling Terjangkau
        col_top, col_low = st.columns(2)
        dist_rank = (
            filtered.groupby(["city", "district"])
            .agg(jumlah=("price_in_rp", "count"), median_m2_jt=("rp_m2_juta", "median"))
            .reset_index()
        )
        dist_rank = dist_rank[dist_rank["jumlah"] >= 5]
        dist_rank["label"] = dist_rank["district"] + " (" + dist_rank["city"] + ")"

        if not dist_rank.empty:
            top12 = dist_rank.sort_values("median_m2_jt", ascending=False).head(12).sort_values("median_m2_jt")
            low12 = dist_rank.sort_values("median_m2_jt", ascending=True).head(12).sort_values("median_m2_jt", ascending=False)

            fig_top = px.bar(
                top12, x="median_m2_jt", y="label", orientation="h",
                title="Top Kawasan Termahal (Median Juta Rp/m²)",
                labels={"median_m2_jt": "Median Juta Rp/m²", "label": ""},
                color="median_m2_jt", color_continuous_scale="Reds",
            )
            fig_top.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
            col_top.plotly_chart(fig_top, width="stretch")

            fig_low = px.bar(
                low12, x="median_m2_jt", y="label", orientation="h",
                title="Top Kawasan Paling Terjangkau (Median Juta Rp/m²)",
                labels={"median_m2_jt": "Median Juta Rp/m²", "label": ""},
                color="median_m2_jt", color_continuous_scale="Teal_r",
            )
            fig_low.update_layout(height=400, showlegend=False, coloraxis_showscale=False)
            col_low.plotly_chart(fig_low, width="stretch")


# ==============================================================================
# TAB 3: MODEL CARD & METODOLOGI
# ==============================================================================
with tab_model:
    st.subheader("Transparansi Pipeline, Evaluasi Model & Audit Data")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        st.markdown("#### Perbandingan Performa Model (Holdout Test Set)")
        comp_df = pd.DataFrame(metadata["model_comparison"])
        st.dataframe(comp_df, width="stretch", hide_index=True)

        fig_comp = px.bar(
            comp_df.sort_values("Test MAPE (%)", ascending=False),
            x="Test MAPE (%)",
            y="Model",
            orientation="h",
            text="Test MAPE (%)",
            title="Perbandingan Error Persentase (MAPE % — Makin Kecil Makin Baik)",
            color="Test R2 (Log)",
            color_continuous_scale="Viridis",
        )
        fig_comp.update_layout(height=350)
        st.plotly_chart(fig_comp, width="stretch")

    with col_m2:
        st.markdown("#### Faktor Penentu Harga (Permutation Importance)")
        imp_df = pd.DataFrame(metadata["feature_importance"]).head(12).sort_values("importance_mean")
        fig_imp = px.bar(
            imp_df,
            x="importance_mean",
            y="feature",
            orientation="h",
            title="Top 12 Fitur Paling Berpengaruh terhadap R²",
            labels={"importance_mean": "Penurunan R² saat Fitur Diacak", "feature": "Fitur"},
            color="importance_mean",
            color_continuous_scale="Teal",
        )
        fig_imp.update_layout(height=350, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

        st.markdown("#### Audit Penyaringan Kualitas Data")
        audit_df = pd.DataFrame(
            [{"Tahap Pembersihan": k, "Jumlah Baris": v} for k, v in metadata["cleaning_audit"].items()]
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)

    st.info(
        f"**Catatan Metodologi:** Target harga dilatih menggunakan transformasi `log1p` di dalam `TransformedTargetRegressor` "
        f"dan seluruh imputasi/encoding dibungkus dalam `Pipeline` agar bebas dari kebocoran data (*data leakage*). "
        f"Pada uji validasi holdout ({metadata['test_rows']:,} properti), **{metadata['within_30_pct']:.1f}%** prediksi "
        f"berada dalam rentang ±30% dari harga listing, dan interval kuantil P15–P85 mencakup **{metadata['interval_coverage_pct']:.1f}%** harga aktual."
    )

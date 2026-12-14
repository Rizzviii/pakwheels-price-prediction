"""
PakWheels Used Car Price Estimator
====================================
Streamlit web app — professional UI
  Page 1 : Price Estimator
  Page 2 : Model Analytics & Comparison
  Page 3 : Dataset Explorer
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE, "..", "models", "best_model.joblib")
META_PATH   = os.path.join(BASE, "..", "models", "model_metadata.joblib")
DATA_PATH   = os.path.join(BASE, "..", "data",   "cleaned_listings.csv")
PLOT_DIR    = os.path.join(BASE, "..", "data")
CURRENT_YEAR = 2026

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PakWheels Price Estimator",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] {
    background-color: #0f1117;
}
[data-testid="stSidebar"] {
    background-color: #161b22;
    border-right: 1px solid #30363d;
}

/* ── Header banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a73e8 0%, #0d47a1 100%);
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    display: flex;
    align-items: center;
    gap: 20px;
}
.hero-banner h1 {
    color: #ffffff !important;
    font-size: 2.2rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.hero-banner p {
    color: #c8d8f8 !important;
    font-size: 1rem !important;
    margin: 6px 0 0 0 !important;
}

/* ── Section headers ── */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #58a6ff;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 24px 0 12px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #21262d;
}

/* ── Input card ── */
.input-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 24px;
    margin-bottom: 16px;
}

/* ── Result card ── */
.result-card {
    background: linear-gradient(135deg, #0d2137 0%, #0a1628 100%);
    border: 1px solid #1a73e8;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    margin: 24px 0;
}
.result-price {
    font-size: 2.8rem;
    font-weight: 800;
    color: #58a6ff;
    margin: 0;
}
.result-lakh {
    font-size: 1.3rem;
    color: #8b949e;
    margin: 4px 0 0 0;
}
.result-label {
    font-size: 0.85rem;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}

/* ── Range cards ── */
.range-grid {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    gap: 12px;
    margin: 20px 0;
}
.range-card {
    border-radius: 10px;
    padding: 16px;
    text-align: center;
}
.range-card.low  { background:#1a2a1a; border:1px solid #2ea043; }
.range-card.mid  { background:#0d2137; border:1px solid #1a73e8; }
.range-card.high { background:#2a1a1a; border:1px solid #f85149; }
.range-card .label { font-size:0.75rem; color:#8b949e; text-transform:uppercase; letter-spacing:0.1em; }
.range-card .value { font-size:1.1rem; font-weight:700; margin-top:4px; }
.range-card.low  .value { color:#3fb950; }
.range-card.mid  .value { color:#58a6ff; }
.range-card.high .value { color:#f85149; }

/* ── Metric badges ── */
.badge-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin: 16px 0;
}
.badge {
    background: #21262d;
    border: 1px solid #30363d;
    border-radius: 20px;
    padding: 6px 14px;
    font-size: 0.82rem;
    color: #c9d1d9;
}
.badge span { color: #58a6ff; font-weight: 600; }

/* ── Metric table ── */
.metrics-table {
    width: 100%;
    border-collapse: collapse;
    margin: 16px 0;
    font-size: 0.9rem;
}
.metrics-table th {
    background: #21262d;
    color: #58a6ff;
    padding: 10px 14px;
    text-align: left;
    font-weight: 600;
    border-bottom: 2px solid #30363d;
}
.metrics-table td {
    padding: 10px 14px;
    border-bottom: 1px solid #21262d;
    color: #c9d1d9;
}
.metrics-table tr:hover td { background: #161b22; }
.metrics-table .best-row td { color: #3fb950; font-weight: 600; }
.metrics-table .tag {
    background: #1f6feb;
    color: white;
    border-radius: 4px;
    padding: 2px 8px;
    font-size: 0.75rem;
    margin-left: 6px;
}

/* ── Disclaimer ── */
.disclaimer {
    background: #161b22;
    border-left: 3px solid #d29922;
    border-radius: 0 8px 8px 0;
    padding: 12px 16px;
    color: #8b949e;
    font-size: 0.82rem;
    margin-top: 20px;
}

/* ── Sidebar ── */
.sidebar-logo {
    text-align: center;
    padding: 20px 0 10px 0;
}
.sidebar-logo h2 {
    color: #58a6ff !important;
    font-size: 1.3rem !important;
    margin: 8px 0 2px 0 !important;
}
.sidebar-logo p {
    color: #8b949e !important;
    font-size: 0.8rem !important;
    margin: 0 !important;
}
.nav-divider {
    border: none;
    border-top: 1px solid #30363d;
    margin: 16px 0;
}
.stat-box {
    background: #21262d;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.82rem;
    color: #c9d1d9;
}
.stat-box span { color: #58a6ff; font-weight: 600; float: right; }

/* ── Streamlit overrides ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label {
    color: #c9d1d9 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
}
div.stButton > button {
    background: linear-gradient(135deg, #1a73e8, #0d47a1) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 12px 24px !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
div.stButton > button:hover { opacity: 0.88 !important; }
</style>
""", unsafe_allow_html=True)


# ── Load resources ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, None
    return joblib.load(MODEL_PATH), joblib.load(META_PATH)

@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)

model, meta = load_model()
df          = load_data()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2.5rem">🚗</div>
        <h2>PakWheels AI</h2>
        <p>Used Car Price Estimator</p>
    </div>
    <hr class="nav-divider">
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠  Price Estimator", "📊  Model Analytics", "🗂️  Dataset Explorer"],
        label_visibility="collapsed"
    )

    st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)

    # Live dataset stats
    if df is not None:
        st.markdown("**Dataset Stats**")
        st.markdown(f"""
        <div class="stat-box">Listings <span>{len(df):,}</span></div>
        <div class="stat-box">Makes <span>{df['make'].nunique()}</span></div>
        <div class="stat-box">Models <span>{df['model'].nunique()}</span></div>
        <div class="stat-box">Year Range <span>{int(df['model_year'].min())}–{int(df['model_year'].max())}</span></div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="nav-divider">', unsafe_allow_html=True)
    st.markdown("""
    <div style="color:#8b949e; font-size:0.78rem; line-height:1.6;">
        <b style="color:#c9d1d9;">AIL-301 ML Lab</b><br>
        Fall 2026 · Bahria University<br><br>
        Baqar Rizvi <span style="color:#58a6ff">02-134241-060</span><br>
        Saim Ali Ghafoor <span style="color:#58a6ff">02-134241-078</span>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — PRICE ESTIMATOR
# ═══════════════════════════════════════════════════════════════════════════════
if "Price Estimator" in page:

    # Hero banner
    st.markdown("""
    <div class="hero-banner">
        <div style="font-size:3rem">🚗</div>
        <div>
            <h1>Used Car Price Estimator</h1>
            <p>AI-powered price prediction trained on 5,500+ real PakWheels listings</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("⚠️ No trained model found. Run `notebooks/02_modelling.ipynb` first.")
        st.stop()

    # ── Input Section ─────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Car Details</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("**🏭 Manufacturer**")
        makes = sorted(df["make"].unique().tolist()) if df is not None else ["Toyota"]
        make  = st.selectbox("Make", makes, label_visibility="collapsed")

        models_for_make = sorted(df[df["make"] == make]["model"].unique().tolist()) if df is not None else ["Corolla"]
        st.markdown("**🚘 Model**")
        car_model = st.selectbox("Model", models_for_make, label_visibility="collapsed")

        st.markdown("**📅 Model Year**")
        model_year = st.selectbox("Year", list(range(CURRENT_YEAR, 1989, -1)), label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("**📏 Mileage (km)**")
        mileage_km = st.number_input("Mileage", min_value=0, max_value=500000,
                                      value=50000, step=1000, label_visibility="collapsed")

        st.markdown("**⚙️ Engine Capacity (cc)**")
        engine_cc  = st.number_input("Engine", min_value=600, max_value=6000,
                                      value=1300, step=100, label_visibility="collapsed")

        st.markdown("**⛽ Fuel Type**")
        fuel_type  = st.selectbox("Fuel", ["Petrol", "Diesel", "Hybrid", "CNG", "LPG", "Electric"],
                                   label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("**⚙️ Transmission**")
        transmission = st.selectbox("Transmission", ["Automatic", "Manual"],
                                     label_visibility="collapsed")

        st.markdown("**🏭 Assembly**")
        assembly = st.selectbox("Assembly", ["Local", "Imported"],
                                 label_visibility="collapsed")

        st.markdown("**📊 Condition**")
        condition = st.select_slider("Condition", options=["Poor", "Fair", "Good", "Very Good", "Excellent"],
                                      value="Good")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("")
    estimate_btn = st.button("🔍  Estimate Price Now", use_container_width=True)

    # ── Prediction ────────────────────────────────────────────────────────────
    if estimate_btn:
        car_age          = CURRENT_YEAR - model_year
        mileage_per_year = mileage_km / max(car_age, 1)

        if df is not None:
            make_counts   = df["make"].value_counts()
            model_counts  = df["model"].value_counts()
            make_grouped  = "Other" if (make not in make_counts.index or make_counts[make] < 50) else make
            model_grouped = "Other" if (car_model not in model_counts.index or model_counts[car_model] < 30) else car_model
        else:
            make_grouped, model_grouped = make, car_model

        input_df = pd.DataFrame([{
            "model_year"      : model_year,
            "car_age"         : car_age,
            "mileage_km"      : mileage_km,
            "mileage_per_year": mileage_per_year,
            "engine_cc"       : engine_cc,
            "make_grouped"    : make_grouped,
            "model_grouped"   : model_grouped,
            "fuel_type"       : fuel_type,
            "transmission"    : transmission,
            "assembly"        : assembly,
            "city"            : "Unknown",
        }])

        pred_price = np.expm1(model.predict(input_df)[0])

        # Condition multiplier
        condition_mult = {"Poor": 0.80, "Fair": 0.90, "Good": 1.00,
                          "Very Good": 1.08, "Excellent": 1.15}
        pred_price *= condition_mult[condition]

        low  = pred_price * 0.90
        high = pred_price * 1.10

        # Main result card
        st.markdown(f"""
        <div class="result-card">
            <p class="result-label">Estimated Asking Price</p>
            <p class="result-price">PKR {pred_price:,.0f}</p>
            <p class="result-lakh">{pred_price/1e5:.2f} Lakh</p>
        </div>
        """, unsafe_allow_html=True)

        # Range cards
        st.markdown(f"""
        <div class="range-grid">
            <div class="range-card low">
                <div class="label">Low Estimate</div>
                <div class="value">PKR {low/1e5:.1f}L</div>
            </div>
            <div class="range-card mid">
                <div class="label">Best Estimate</div>
                <div class="value">PKR {pred_price/1e5:.1f}L</div>
            </div>
            <div class="range-card high">
                <div class="label">High Estimate</div>
                <div class="value">PKR {high/1e5:.1f}L</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Car summary badges
        st.markdown(f"""
        <div class="badge-row">
            <div class="badge">Make <span>{make}</span></div>
            <div class="badge">Model <span>{car_model}</span></div>
            <div class="badge">Year <span>{model_year}</span></div>
            <div class="badge">Mileage <span>{mileage_km:,} km</span></div>
            <div class="badge">Engine <span>{engine_cc} cc</span></div>
            <div class="badge">Fuel <span>{fuel_type}</span></div>
            <div class="badge">Gear <span>{transmission}</span></div>
            <div class="badge">Condition <span>{condition}</span></div>
            <div class="badge">Model <span>{meta['best_model_name']}</span></div>
        </div>
        """, unsafe_allow_html=True)

        # Disclaimer
        st.markdown("""
        <div class="disclaimer">
            ⚠️ <b>Disclaimer:</b> This is an AI-generated estimate based on historical PakWheels listings.
            Actual sale price depends on the car's physical condition, service history, negotiation,
            and current market demand. This tool is for guidance only and does not constitute
            an official valuation.
        </div>
        """, unsafe_allow_html=True)

        # Similar cars from dataset
        if df is not None:
            st.markdown('<p class="section-header">Similar Cars in Dataset</p>', unsafe_allow_html=True)
            similar = df[
                (df["make"] == make) &
                (df["model_year"].between(model_year - 2, model_year + 2)) &
                (df["transmission"] == transmission)
            ].copy()
            similar["Price (Lakh)"] = (similar["price_pkr"] / 1e5).round(1)
            similar["Mileage (km)"] = similar["mileage_km"].apply(lambda x: f"{x:,.0f}")
            similar["Year"]         = similar["model_year"].astype(int)

            if len(similar) > 0:
                show_cols = ["make", "model", "Year", "Mileage (km)", "fuel_type",
                             "transmission", "engine_cc", "Price (Lakh)"]
                show_cols = [c for c in show_cols if c in similar.columns]
                st.dataframe(
                    similar[show_cols].head(8).reset_index(drop=True),
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info("No similar cars found in the dataset for this make and year range.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Analytics" in page:

    st.markdown("""
    <div class="hero-banner">
        <div style="font-size:3rem">📊</div>
        <div>
            <h1>Model Analytics</h1>
            <p>Performance comparison of all regression models on the held-out test set</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if meta is None:
        st.error("⚠️ Run `notebooks/02_modelling.ipynb` first.")
        st.stop()

    results_df = meta["results_df"]
    best_name  = meta["best_model_name"]

    # ── Key metrics strip ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Best Model Performance</p>', unsafe_allow_html=True)

    best = results_df.loc[best_name]
    r2_col = 'R2' if 'R2' in results_df.columns else 'R\u00b2'
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Model",  best_name)
    c2.metric("Test MAE",    f"PKR {best['MAE']/1e5:.2f}L")
    c3.metric("Test R\u00b2",     f"{best[r2_col]:.4f}")
    c4.metric("Test MAPE",   f"{best['MAPE (%)']:.1f}%")

    # ── Model comparison table ─────────────────────────────────────────────────
    st.markdown('<p class="section-header">All Models — Test Set Metrics</p>', unsafe_allow_html=True)

    rows = ""
    for name, row in results_df.iterrows():
        tag     = '<span class="tag">BEST</span>' if name == best_name else ""
        is_best = 'class="best-row"' if name == best_name else ""
        mae_l   = row["MAE"] / 1e5
        rmse_l  = row["RMSE"] / 1e5
        r2_val  = row["R2"] if "R2" in results_df.columns else row["R\u00b2"]
        rows   += f"""
        <tr {is_best}>
            <td>{name}{tag}</td>
            <td>PKR {mae_l:.2f}L</td>
            <td>PKR {rmse_l:.2f}L</td>
            <td>{r2_val:.4f}</td>
            <td>{row["MAPE (%)"]:.2f}%</td>
        </tr>"""

    st.markdown(f"""
    <table class="metrics-table">
        <thead><tr>
            <th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th><th>MAPE</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    # ── Plots ──────────────────────────────────────────────────────────────────
    def show_plot(filename, caption):
        path = os.path.join(PLOT_DIR, filename)
        if os.path.exists(path):
            st.image(path, caption=caption, use_container_width=True)
        else:
            st.caption(f"_{caption} — run the modelling notebook to generate this plot._")

    st.markdown('<p class="section-header">Model Comparison</p>', unsafe_allow_html=True)
    show_plot("plot_model_comparison.png", "MAE, RMSE and R² across all models")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">Predicted vs Actual</p>', unsafe_allow_html=True)
        show_plot("plot_predicted_vs_actual.png", f"Best model: {best_name}")
    with col2:
        st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
        show_plot("plot_feature_importance.png", "Top 20 features — Random Forest")

    st.markdown('<p class="section-header">Residual Analysis</p>', unsafe_allow_html=True)
    show_plot("plot_residuals.png", "Residuals for all models on test set")

    st.markdown('<p class="section-header">Error by Price Band</p>', unsafe_allow_html=True)
    show_plot("plot_mape_by_band.png", "MAPE breakdown by price range")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DATASET EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif "Explorer" in page:

    st.markdown("""
    <div class="hero-banner">
        <div style="font-size:3rem">🗂️</div>
        <div>
            <h1>Dataset Explorer</h1>
            <p>Explore 3,756 cleaned PakWheels listings used to train the model</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if df is None:
        st.error("⚠️ Dataset not found.")
        st.stop()

    # ── Dataset stats ──────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Overview</p>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Listings",  f"{len(df):,}")
    c2.metric("Unique Makes",    df["make"].nunique())
    c3.metric("Unique Models",   df["model"].nunique())
    c4.metric("Avg Price",       f"PKR {df['price_pkr'].mean()/1e5:.1f}L")
    c5.metric("Median Price",    f"PKR {df['price_pkr'].median()/1e5:.1f}L")

    # ── EDA Plots ──────────────────────────────────────────────────────────────
    def show_plot(filename, caption):
        path = os.path.join(PLOT_DIR, filename)
        if os.path.exists(path):
            st.image(path, caption=caption, use_container_width=True)

    st.markdown('<p class="section-header">Price Distribution</p>', unsafe_allow_html=True)
    show_plot("plot_price_distribution.png", "Raw price vs log-transformed price")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<p class="section-header">Depreciation by Year</p>', unsafe_allow_html=True)
        show_plot("plot_depreciation.png", "Median price by model year")
        st.markdown('<p class="section-header">Price by Make</p>', unsafe_allow_html=True)
        show_plot("plot_price_by_make.png", "Top 15 makes by price range")
        st.markdown('<p class="section-header">Market Coverage</p>', unsafe_allow_html=True)
        show_plot("plot_listings_by_make.png", "Listing count by make")
    with col2:
        st.markdown('<p class="section-header">Price vs Mileage</p>', unsafe_allow_html=True)
        show_plot("plot_price_vs_mileage.png", "Price vs mileage scatter")
        st.markdown('<p class="section-header">Correlation Heatmap</p>', unsafe_allow_html=True)
        show_plot("plot_correlation_heatmap.png", "Feature correlations with price")
        st.markdown('<p class="section-header">Fuel & Transmission</p>', unsafe_allow_html=True)
        show_plot("plot_price_fuel_transmission.png", "Price by fuel type and transmission")

    # ── Filter & Browse ────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Browse Listings</p>', unsafe_allow_html=True)

    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        all_makes   = ["All"] + sorted(df["make"].unique().tolist())
        filter_make = st.selectbox("Filter by Make", all_makes)
    with fc2:
        min_price, max_price = st.slider(
            "Price Range (Lakh PKR)",
            min_value=0, max_value=400,
            value=(0, 400), step=5
        )
    with fc3:
        filter_fuel = st.multiselect(
            "Fuel Type",
            options=df["fuel_type"].unique().tolist(),
            default=df["fuel_type"].unique().tolist()
        )

    filtered = df.copy()
    if filter_make != "All":
        filtered = filtered[filtered["make"] == filter_make]
    filtered = filtered[filtered["price_pkr"].between(min_price * 1e5, max_price * 1e5)]
    if filter_fuel:
        filtered = filtered[filtered["fuel_type"].isin(filter_fuel)]

    filtered_display = filtered.copy()
    filtered_display["Price (Lakh)"]  = (filtered_display["price_pkr"] / 1e5).round(1)
    filtered_display["Mileage (km)"]  = filtered_display["mileage_km"].apply(lambda x: f"{x:,.0f}")
    filtered_display["Year"]          = filtered_display["model_year"].astype(int)

    show_cols = ["make", "model", "Year", "Mileage (km)", "engine_cc",
                 "fuel_type", "transmission", "Price (Lakh)"]

    st.caption(f"Showing {len(filtered_display):,} listings")
    st.dataframe(
        filtered_display[show_cols].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
        height=400
    )

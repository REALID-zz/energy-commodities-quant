"""
Streamlit dashboard for energy & commodity research.
Designed for portfolio managers: signal monitoring, factor analysis,
geospatial views, and weather-demand models.

Run: streamlit run dashboards/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import generate_sample_prices
from src.signals import rolling_zscore, momentum, mean_reversion_signal, composite_signal
from src.factors import momentum_factor, volatility_factor, value_factor, composite_factor
from src.weather import generate_weather_data, weather_demand_model, heating_degree_days
from src.geospatial import generate_vessel_tracks, trade_flow_matrix, chokepoint_exposure
from src.eda import full_profile, correlation_analysis, time_series_eda
from src.llm_research import analyze_sentiment


st.set_page_config(page_title="Energy & Commodities Research", layout="wide")
st.title("Energy & Commodities Quantitative Research")
st.caption("Signal monitoring · Factor analysis · Geospatial · Weather-demand models")


@st.cache_data
def load_data():
    prices = generate_sample_prices()
    weather = generate_weather_data()
    vessels = generate_vessel_tracks()
    return prices, weather, vessels


prices, weather, vessels = load_data()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Signals", "Factors", "Geospatial", "Weather & Demand", "LLM Research"
])


# ── Tab 1: Signal Monitor ──
with tab1:
    st.header("Trading Signals")
    col1, col2 = st.columns([1, 3])

    with col1:
        commodity = st.selectbox("Commodity", prices.columns.tolist())
        zscore_window = st.slider("Z-Score Window", 5, 60, 20)
        mom_lookback = st.slider("Momentum Lookback", 5, 40, 10)

    series = prices[commodity]
    z = rolling_zscore(series, zscore_window)
    mom = momentum(series, mom_lookback)
    mr = mean_reversion_signal(series, zscore_window)
    comp = composite_signal(series)

    with col2:
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

        axes[0].plot(series.index, series, color="#1a73e8", linewidth=0.8)
        axes[0].set_ylabel("Price")
        axes[0].set_title(f"{commodity} — Price", fontweight="bold")

        axes[1].plot(z.index, z, color="#e53935", linewidth=0.6)
        axes[1].axhline(0, color="gray", linewidth=0.5)
        axes[1].axhline(2, color="gray", linestyle="--", linewidth=0.5)
        axes[1].axhline(-2, color="gray", linestyle="--", linewidth=0.5)
        axes[1].set_ylabel("Z-Score")
        axes[1].set_title(f"Rolling Z-Score ({zscore_window}d)", fontweight="bold")

        axes[2].plot(comp.index, comp, color="#43a047", linewidth=0.6)
        axes[2].axhline(0, color="gray", linewidth=0.5)
        axes[2].set_ylabel("Signal")
        axes[2].set_title("Composite Signal", fontweight="bold")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("Latest Signal Values")
    latest = pd.DataFrame({
        "Z-Score": [f"{z.iloc[-1]:.3f}"],
        "Momentum": [f"{mom.iloc[-1]:.4f}"],
        "Mean-Rev": [f"{mr.iloc[-1]:.1f}"],
        "Composite": [f"{comp.iloc[-1]:.3f}"],
    })
    st.dataframe(latest, use_container_width=True)


# ── Tab 2: Factor Analysis ──
with tab2:
    st.header("Cross-Sectional Factor Ranking")

    mom_f = momentum_factor(prices, lookback=20)
    vol_f = volatility_factor(prices, window=20)
    val_f = value_factor(prices, long_window=120)
    comp_f = composite_factor(prices)

    st.subheader("Composite Factor Scores (Latest)")
    latest_scores = comp_f.iloc[-1].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#43a047" if v > 0 else "#e53935" for v in latest_scores.values]
    ax.barh(latest_scores.index, latest_scores.values, color=colors)
    ax.set_xlabel("Composite Factor Score")
    ax.set_title("Cross-Sectional Ranking", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.subheader("Factor Heatmap (Last 60 Days)")
    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(comp_f.iloc[-60:].T, cmap="RdYlGn", center=0, ax=ax, xticklabels=10)
    ax.set_title("Composite Factor Over Time", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Tab 3: Geospatial ──
with tab3:
    st.header("Maritime & Logistics")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Trade Flow Matrix")
        flows = trade_flow_matrix(vessels)
        st.dataframe(flows.head(15), use_container_width=True)

    with col2:
        st.subheader("Chokepoint Exposure")
        choke = chokepoint_exposure(vessels)
        st.dataframe(choke, use_container_width=True)

    st.subheader("Vessel Positions (Sample)")
    latest_vessels = vessels[vessels["timestamp"] == vessels["timestamp"].max()]
    st.map(latest_vessels.rename(columns={"lat": "latitude", "lon": "longitude"}))


# ── Tab 4: Weather & Demand ──
with tab4:
    st.header("Weather-Driven Demand Model")

    demand = weather_demand_model(weather, "natural_gas")
    hdd = heating_degree_days(weather)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Natural Gas Demand Index")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(demand["date"], demand["demand_index"], color="#1a73e8", linewidth=0.8)
        ax.set_ylabel("Demand Index")
        ax.set_title("Weather-Driven Demand Estimate", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Heating Degree Days")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(hdd["date"], hdd["total_hdd"], color="#ff7043", width=1)
        ax.set_ylabel("Total HDD")
        ax.set_title("Aggregate Heating Degree Days", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ── Tab 5: LLM Research ──
with tab5:
    st.header("AI-Powered Market Research")
    st.caption("Enter news text or market report to analyze")

    user_text = st.text_area(
        "Paste article / news / report here:",
        height=200,
        value="OPEC+ agreed to extend production cuts through Q2 2026, removing 1.2 million bpd from the market. Meanwhile, China's crude imports rose 8% YoY in November, signaling strong demand recovery. US crude inventories fell by 3.2 million barrels last week, below the 5-year seasonal average.",
    )

    if st.button("Analyze"):
        with st.spinner("Running LLM analysis..."):
            result = analyze_sentiment(user_text)

        col1, col2 = st.columns(2)
        with col1:
            sentiment_val = result.get("sentiment", 0)
            color = "#43a047" if sentiment_val > 0 else "#e53935"
            st.metric("Sentiment", f"{sentiment_val:+.2f}", delta=None)
            st.metric("Confidence", f"{result.get('confidence', 0):.0%}")
            st.write("**Supply/Demand Impact:**", result.get("supply_demand_impact", "N/A"))

        with col2:
            st.write("**Commodities Mentioned:**")
            for c in result.get("commodities_mentioned", []):
                st.write(f"  • {c}")
            st.write("**Key Drivers:**")
            for d in result.get("key_drivers", []):
                st.write(f"  • {d}")

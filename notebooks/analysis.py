"""
End-to-end commodity quantitative analysis demo.
Generates signals, runs forecasting, and evaluates cross-sectional factors.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.utils import generate_sample_prices, save_sample_data
from src.signals import rolling_zscore, momentum, mean_reversion_signal, composite_signal, volatility_regime
from src.factors import momentum_factor, volatility_factor, value_factor, composite_factor
from src.forecasting import decompose_series, walk_forward_backtest


def main():
    print("=" * 60)
    print("ENERGY & COMMODITIES QUANTITATIVE ANALYSIS")
    print("=" * 60)

    # --- 1. Generate & Load Data ---
    print("\n[1] Generating sample commodity price data...")
    prices = generate_sample_prices()
    save_sample_data()
    print(f"    Commodities: {list(prices.columns)}")
    print(f"    Date range: {prices.index[0].date()} → {prices.index[-1].date()}")
    print(f"    Observations: {len(prices)}")

    # --- 2. Signal Construction ---
    print("\n[2] Constructing trading signals for WTI Crude...")
    wti = prices["WTI_Crude"]

    z_signal = rolling_zscore(wti, window=20)
    mom_signal = momentum(wti, lookback=10)
    mr_signal = mean_reversion_signal(wti, window=20)
    comp_signal = composite_signal(wti)
    vol_regime = volatility_regime(wti)

    print(f"    Z-score (latest):        {z_signal.iloc[-1]:.3f}")
    print(f"    Momentum (latest):       {mom_signal.iloc[-1]:.4f}")
    print(f"    Mean-rev signal:         {mr_signal.iloc[-1]:.1f}")
    print(f"    Composite signal:        {comp_signal.iloc[-1]:.3f}")
    print(f"    Volatility regime:       {vol_regime.iloc[-1]}")

    # --- 3. Time-Series Decomposition ---
    print("\n[3] Decomposing WTI price series...")
    decomp = decompose_series(wti, period=63)
    trend = decomp["trend"].dropna()
    print(f"    Trend start: {trend.iloc[0]:.2f}  →  Trend end: {trend.iloc[-1]:.2f}")
    print(f"    Trend change: {((trend.iloc[-1] / trend.iloc[0]) - 1) * 100:.1f}%")

    # --- 4. Walk-Forward Backtest ---
    print("\n[4] Running walk-forward forecast backtest (ARIMA)...")
    bt = walk_forward_backtest(wti, train_window=120, forecast_horizon=5, model_type="arima")
    if len(bt) > 0:
        print(f"    Forecast windows: {len(bt)}")
        print(f"    Mean MAE:         ${bt['mae'].mean():.2f}")
        print(f"    Direction accuracy: {bt['direction_accuracy'].mean():.1%}")
    else:
        print("    Insufficient data for backtest")

    # --- 5. Cross-Sectional Factors ---
    print("\n[5] Computing cross-sectional factor scores...")
    mom_f = momentum_factor(prices, lookback=20)
    vol_f = volatility_factor(prices, window=20)
    val_f = value_factor(prices, long_window=120)
    comp_f = composite_factor(prices)

    latest = comp_f.iloc[-1].sort_values(ascending=False)
    print("    Composite factor ranking (latest):")
    for commodity, score in latest.items():
        print(f"      {commodity:15s}  {score:+.3f}")

    # --- 6. Generate Charts ---
    print("\n[6] Generating analysis charts...")
    output_dir = Path(__file__).resolve().parent.parent / "output"
    output_dir.mkdir(exist_ok=True)

    sns.set_theme(style="darkgrid")

    # Chart 1: Price + Signals
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    axes[0].plot(wti.index, wti.values, color="#1a73e8", linewidth=0.8)
    axes[0].set_title("WTI Crude Oil Price", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Price ($)")

    axes[1].plot(z_signal.index, z_signal.values, color="#e53935", linewidth=0.6, alpha=0.8)
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].axhline(2, color="gray", linewidth=0.5, linestyle="--")
    axes[1].axhline(-2, color="gray", linewidth=0.5, linestyle="--")
    axes[1].set_title("20-Day Rolling Z-Score", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Z-Score")

    axes[2].plot(comp_signal.index, comp_signal.values, color="#43a047", linewidth=0.6, alpha=0.8)
    axes[2].axhline(0, color="gray", linewidth=0.5)
    axes[2].set_title("Composite Signal", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("Signal Strength")

    plt.tight_layout()
    fig.savefig(output_dir / "signals.png", dpi=150)
    plt.close()

    # Chart 2: Factor Heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    factor_data = comp_f.iloc[-60:]
    sns.heatmap(factor_data.T, cmap="RdYlGn", center=0, ax=ax,
                xticklabels=20, yticklabels=True, cbar_kws={"label": "Factor Score"})
    ax.set_title("Composite Factor Scores (Last 60 Days)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "factor_heatmap.png", dpi=150)
    plt.close()

    # Chart 3: Correlation matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = prices.pct_change().dropna().corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                ax=ax, square=True)
    ax.set_title("Return Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_dir / "correlation.png", dpi=150)
    plt.close()

    print(f"    Saved charts to {output_dir}/")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

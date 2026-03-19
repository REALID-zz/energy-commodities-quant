"""
Data panelization framework for commodity research.
Converts heterogeneous time-series, cross-sectional, and alternative data
into clean panel datasets ready for modeling.

Key domain from JD: data panelization.
"""

import numpy as np
import pandas as pd


def build_commodity_panel(price_data: pd.DataFrame,
                          inventory_data: pd.DataFrame | None = None,
                          weather_data: pd.DataFrame | None = None,
                          sentiment_data: pd.DataFrame | None = None,
                          freq: str = "W") -> pd.DataFrame:
    """
    Merge multiple data sources into a single panel dataset.
    Rows: (date, commodity) pairs.
    """
    prices_long = price_data.reset_index().melt(
        id_vars=price_data.index.name or "index",
        var_name="commodity",
        value_name="price",
    ).rename(columns={price_data.index.name or "index": "date"})

    prices_long["date"] = pd.to_datetime(prices_long["date"])
    panel = prices_long.set_index("date").groupby("commodity").resample(freq).last().reset_index()

    panel = add_return_features(panel)
    panel = add_technical_features(panel)

    if inventory_data is not None:
        panel = panel.merge(inventory_data, on=["date", "commodity"], how="left")

    if weather_data is not None:
        weather_agg = weather_data.groupby("date").agg(
            avg_temp=("temperature_c", "mean"),
            total_hdd=("temperature_c", lambda x: np.maximum(18 - x, 0).sum()),
            total_cdd=("temperature_c", lambda x: np.maximum(x - 18, 0).sum()),
        ).reset_index()
        weather_agg["date"] = pd.to_datetime(weather_agg["date"])
        weather_resampled = weather_agg.set_index("date").resample(freq).mean().reset_index()
        panel = panel.merge(weather_resampled, on="date", how="left")

    if sentiment_data is not None:
        panel = panel.merge(sentiment_data, on=["date", "commodity"], how="left")

    return panel.sort_values(["commodity", "date"]).reset_index(drop=True)


def add_return_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add return-based features to panel."""
    df = panel.copy()
    for lookback in [1, 5, 10, 20]:
        df[f"return_{lookback}d"] = df.groupby("commodity")["price"].pct_change(lookback)
    df["log_return_1d"] = np.log(df["price"] / df.groupby("commodity")["price"].shift(1))
    return df


def add_technical_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicator features per commodity."""
    df = panel.copy()

    for window in [5, 10, 20, 60]:
        df[f"sma_{window}"] = df.groupby("commodity")["price"].transform(
            lambda x: x.rolling(window).mean()
        )
        df[f"vol_{window}d"] = df.groupby("commodity")["price"].transform(
            lambda x: x.pct_change().rolling(window).std() * np.sqrt(252)
        )

    df["price_vs_sma20"] = (df["price"] - df["sma_20"]) / df["sma_20"]
    df["price_vs_sma60"] = (df["price"] - df["sma_60"]) / df["sma_60"]

    df["zscore_20"] = df.groupby("commodity")["price"].transform(
        lambda x: (x - x.rolling(20).mean()) / x.rolling(20).std()
    )

    return df


def add_forward_returns(panel: pd.DataFrame, horizons: list[int] | None = None) -> pd.DataFrame:
    """Add forward return columns for supervised learning targets."""
    if horizons is None:
        horizons = [1, 5, 10, 20]

    df = panel.copy()
    for h in horizons:
        df[f"fwd_return_{h}d"] = df.groupby("commodity")["price"].transform(
            lambda x: x.pct_change(h).shift(-h)
        )
    return df


def lag_features(panel: pd.DataFrame, columns: list[str], lags: list[int]) -> pd.DataFrame:
    """Create lagged versions of features to avoid lookahead bias."""
    df = panel.copy()
    for col in columns:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df.groupby("commodity")[col].shift(lag)
    return df


def winsorize_panel(panel: pd.DataFrame, columns: list[str],
                    lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """Winsorize extreme values in selected columns."""
    df = panel.copy()
    for col in columns:
        lo = df[col].quantile(lower)
        hi = df[col].quantile(upper)
        df[col] = df[col].clip(lo, hi)
    return df


def panel_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Generate summary statistics for the panel dataset."""
    numeric = panel.select_dtypes(include=[np.number])
    summary = numeric.describe().T
    summary["missing_pct"] = (panel.isnull().sum() / len(panel) * 100).reindex(summary.index)
    return summary

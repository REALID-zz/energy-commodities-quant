"""
Exploratory Data Analysis (EDA) toolkit for commodity datasets.
Generates automated statistical profiles, distribution analysis,
correlation studies, and anomaly detection reports.
"""

import numpy as np
import pandas as pd


def full_profile(df: pd.DataFrame) -> dict:
    """Generate comprehensive data profile report."""
    numeric = df.select_dtypes(include=[np.number])
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.value_counts().to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        "duplicates": df.duplicated().sum(),
        "numeric_stats": numeric.describe().to_dict(),
        "skewness": numeric.skew().to_dict(),
        "kurtosis": numeric.kurtosis().to_dict(),
    }


def correlation_analysis(df: pd.DataFrame, method: str = "pearson",
                         threshold: float = 0.7) -> dict:
    """Find highly correlated feature pairs."""
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr(method=method)

    high_corr = []
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            val = corr.iloc[i, j]
            if abs(val) >= threshold:
                high_corr.append({
                    "feature_1": corr.columns[i],
                    "feature_2": corr.columns[j],
                    "correlation": round(val, 4),
                })

    return {
        "correlation_matrix": corr,
        "high_correlations": pd.DataFrame(high_corr),
    }


def distribution_analysis(series: pd.Series, bins: int = 50) -> dict:
    """Analyze distribution of a numeric series."""
    clean = series.dropna()
    return {
        "mean": clean.mean(),
        "median": clean.median(),
        "std": clean.std(),
        "skew": clean.skew(),
        "kurtosis": clean.kurtosis(),
        "min": clean.min(),
        "max": clean.max(),
        "q1": clean.quantile(0.25),
        "q3": clean.quantile(0.75),
        "iqr": clean.quantile(0.75) - clean.quantile(0.25),
        "is_normal": abs(clean.skew()) < 0.5 and abs(clean.kurtosis()) < 3,
        "histogram": np.histogram(clean, bins=bins),
    }


def detect_anomalies(series: pd.Series, method: str = "zscore",
                     threshold: float = 3.0) -> pd.Series:
    """Detect anomalies using z-score or IQR method."""
    if method == "zscore":
        z = (series - series.mean()) / series.std()
        return abs(z) > threshold
    elif method == "iqr":
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        return (series < q1 - threshold * iqr) | (series > q3 + threshold * iqr)
    raise ValueError(f"Unknown method: {method}")


def time_series_eda(df: pd.DataFrame, date_col: str, value_col: str) -> dict:
    """Time-series specific EDA: trend, seasonality indicators, stationarity."""
    ts = df.set_index(date_col)[value_col].dropna()

    daily_returns = ts.pct_change().dropna()
    rolling_30 = ts.rolling(30).mean()
    rolling_90 = ts.rolling(90).mean()

    monthly = ts.groupby(ts.index.month).mean()
    weekday = ts.groupby(ts.index.dayofweek).mean() if hasattr(ts.index, "dayofweek") else None

    return {
        "n_observations": len(ts),
        "date_range": (ts.index.min(), ts.index.max()),
        "avg_daily_return": daily_returns.mean(),
        "daily_volatility": daily_returns.std(),
        "annualized_vol": daily_returns.std() * np.sqrt(252),
        "max_drawdown": (ts / ts.cummax() - 1).min(),
        "trend_up": rolling_30.iloc[-1] > rolling_90.iloc[-1] if len(rolling_90.dropna()) > 0 else None,
        "monthly_seasonality": monthly.to_dict(),
        "weekday_pattern": weekday.to_dict() if weekday is not None else None,
    }


def regime_detection(prices: pd.Series, vol_window: int = 20,
                     n_regimes: int = 3) -> pd.Series:
    """Simple volatility-based regime classification."""
    vol = prices.pct_change().rolling(vol_window).std() * np.sqrt(252)
    thresholds = vol.quantile([1 / n_regimes * i for i in range(1, n_regimes)]).values

    regime = pd.Series("medium", index=prices.index)
    regime[vol <= thresholds[0]] = "low_vol"
    if len(thresholds) > 1:
        regime[vol >= thresholds[-1]] = "high_vol"
    return regime


def generate_eda_report(df: pd.DataFrame, name: str = "dataset") -> str:
    """Generate a text-based EDA report."""
    profile = full_profile(df)
    lines = [
        f"=== EDA Report: {name} ===",
        f"Shape: {profile['shape'][0]} rows × {profile['shape'][1]} columns",
        f"Duplicates: {profile['duplicates']}",
        "",
        "Missing values:",
    ]
    for col, pct in profile["missing_pct"].items():
        if pct > 0:
            lines.append(f"  {col}: {pct:.1f}%")

    if not any(v > 0 for v in profile["missing_pct"].values()):
        lines.append("  None")

    lines.append("\nSkewness (|skew| > 1):")
    for col, skew in profile["skewness"].items():
        if abs(skew) > 1:
            lines.append(f"  {col}: {skew:.2f}")

    return "\n".join(lines)

"""
Signal construction for energy & commodity markets.
Implements rolling z-score, momentum, mean-reversion, and volatility regime signals.
"""

import numpy as np
import pandas as pd


def rolling_zscore(prices: pd.Series, window: int = 20) -> pd.Series:
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    return (prices - rolling_mean) / rolling_std.replace(0, np.nan)


def momentum(prices: pd.Series, lookback: int = 10) -> pd.Series:
    return prices.pct_change(lookback)


def mean_reversion_signal(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    upper = rolling_mean + num_std * rolling_std
    lower = rolling_mean - num_std * rolling_std

    signal = pd.Series(0.0, index=prices.index)
    signal[prices < lower] = 1.0   # oversold → buy signal
    signal[prices > upper] = -1.0  # overbought → sell signal
    return signal


def carry_signal(front: pd.Series, second: pd.Series) -> pd.Series:
    """Roll yield: positive when market is in backwardation (front > second)."""
    return (front - second) / second


def volatility_regime(prices: pd.Series, short_window: int = 10, long_window: int = 60,
                      threshold: float = 1.2) -> pd.Series:
    short_vol = prices.pct_change().rolling(short_window).std() * np.sqrt(252)
    long_vol = prices.pct_change().rolling(long_window).std() * np.sqrt(252)
    ratio = short_vol / long_vol.replace(0, np.nan)

    regime = pd.Series("normal", index=prices.index)
    regime[ratio > threshold] = "high_vol"
    regime[ratio < 1 / threshold] = "low_vol"
    return regime


def composite_signal(prices: pd.Series, weights: dict | None = None) -> pd.Series:
    """Weighted combination of z-score, momentum, and mean-reversion signals."""
    if weights is None:
        weights = {"zscore": 0.4, "momentum": 0.3, "mean_rev": 0.3}

    z = rolling_zscore(prices).clip(-3, 3) / 3
    m = momentum(prices).clip(-0.5, 0.5) / 0.5
    r = mean_reversion_signal(prices)

    return weights["zscore"] * (-z) + weights["momentum"] * m + weights["mean_rev"] * r

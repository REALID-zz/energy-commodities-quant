"""
Cross-sectional factor construction for commodity universe.
Ranks commodities by momentum, carry, value, and volatility factors.
"""

import numpy as np
import pandas as pd


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Rank each row (date) across columns (commodities), normalized to [-1, 1]."""
    ranked = df.rank(axis=1, pct=True)
    return ranked * 2 - 1


def momentum_factor(prices: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    returns = prices.pct_change(lookback)
    return cross_sectional_rank(returns)


def carry_factor(front_prices: pd.DataFrame, back_prices: pd.DataFrame) -> pd.DataFrame:
    roll_yield = (front_prices - back_prices) / back_prices
    return cross_sectional_rank(roll_yield)


def volatility_factor(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    vol = prices.pct_change().rolling(window).std() * np.sqrt(252)
    return cross_sectional_rank(-vol)  # low vol ranked higher


def value_factor(prices: pd.DataFrame, long_window: int = 252) -> pd.DataFrame:
    long_ma = prices.rolling(long_window).mean()
    deviation = (prices - long_ma) / long_ma
    return cross_sectional_rank(-deviation)  # undervalued ranked higher


def composite_factor(prices: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    if weights is None:
        weights = {"momentum": 0.35, "volatility": 0.25, "value": 0.40}

    mom = momentum_factor(prices)
    vol = volatility_factor(prices)
    val = value_factor(prices)

    return (weights["momentum"] * mom
            + weights["volatility"] * vol
            + weights["value"] * val)


def factor_returns(factor_scores: pd.DataFrame, forward_returns: pd.DataFrame,
                   n_quantiles: int = 5) -> pd.DataFrame:
    """Calculate factor-sorted portfolio returns by quantile."""
    results = []

    for date in factor_scores.index:
        if date not in forward_returns.index:
            continue
        scores = factor_scores.loc[date].dropna()
        rets = forward_returns.loc[date].reindex(scores.index).dropna()
        if len(rets) < n_quantiles:
            continue

        quantiles = pd.qcut(scores[rets.index], n_quantiles, labels=False, duplicates="drop")
        for q in range(n_quantiles):
            mask = quantiles == q
            if mask.sum() > 0:
                results.append({
                    "date": date,
                    "quantile": q + 1,
                    "return": rets[mask].mean(),
                })

    return pd.DataFrame(results)

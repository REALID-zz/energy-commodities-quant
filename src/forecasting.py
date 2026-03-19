"""
Time-series forecasting for commodity prices.
Implements ARIMA, exponential smoothing, and seasonal decomposition.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose


def arima_forecast(prices: pd.Series, order: tuple = (2, 1, 2),
                   forecast_steps: int = 10) -> pd.Series:
    model = ARIMA(prices.dropna(), order=order)
    fitted = model.fit()
    forecast = fitted.forecast(steps=forecast_steps)
    return forecast


def ets_forecast(prices: pd.Series, seasonal_periods: int = 5,
                 forecast_steps: int = 10) -> pd.Series:
    model = ExponentialSmoothing(
        prices.dropna(),
        trend="add",
        seasonal="add" if len(prices.dropna()) >= 2 * seasonal_periods else None,
        seasonal_periods=seasonal_periods if len(prices.dropna()) >= 2 * seasonal_periods else None,
    )
    fitted = model.fit(optimized=True)
    return fitted.forecast(steps=forecast_steps)


def decompose_series(prices: pd.Series, period: int = 20,
                     model: str = "additive") -> dict:
    result = seasonal_decompose(prices.dropna(), model=model, period=period)
    return {
        "trend": result.trend,
        "seasonal": result.seasonal,
        "residual": result.resid,
    }


def walk_forward_backtest(prices: pd.Series, train_window: int = 120,
                          forecast_horizon: int = 5,
                          model_type: str = "arima") -> pd.DataFrame:
    """Rolling walk-forward backtest for forecast accuracy evaluation."""
    results = []

    for i in range(train_window, len(prices) - forecast_horizon, forecast_horizon):
        train = prices.iloc[i - train_window:i]
        actual = prices.iloc[i:i + forecast_horizon]

        try:
            if model_type == "arima":
                pred = arima_forecast(train, forecast_steps=forecast_horizon)
            else:
                pred = ets_forecast(train, forecast_steps=forecast_horizon)

            mae = np.mean(np.abs(actual.values - pred.values[:len(actual)]))
            direction_acc = np.mean(
                np.sign(actual.values - train.iloc[-1]) == np.sign(pred.values[:len(actual)] - train.iloc[-1])
            )
            results.append({
                "date": prices.index[i],
                "mae": mae,
                "direction_accuracy": direction_acc,
            })
        except Exception:
            continue

    return pd.DataFrame(results)

"""
Utility functions for data loading, cleaning, and sample data generation.
"""

import numpy as np
import pandas as pd
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def generate_sample_prices(commodities: list[str] | None = None,
                           start: str = "2020-01-01",
                           end: str = "2025-12-31",
                           seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic commodity price series with trend, seasonality, and noise."""
    if commodities is None:
        commodities = ["WTI_Crude", "Brent_Crude", "Natural_Gas", "Copper", "Aluminum"]

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    base_prices = {"WTI_Crude": 55, "Brent_Crude": 60, "Natural_Gas": 2.8,
                   "Copper": 6500, "Aluminum": 1800, "Gold": 1800, "Silver": 25}

    data = {}
    for commodity in commodities:
        base = base_prices.get(commodity, 100)
        trend = np.linspace(0, rng.uniform(-0.1, 0.3), n)
        seasonal = 0.03 * np.sin(2 * np.pi * np.arange(n) / 252)
        noise = rng.normal(0, 0.015, n).cumsum()
        log_prices = np.log(base) + trend + seasonal + noise
        data[commodity] = np.exp(log_prices)

    df = pd.DataFrame(data, index=dates)
    return df


def save_sample_data():
    df = generate_sample_prices()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "sample_prices.csv"
    df.to_csv(path)
    print(f"Saved {len(df)} rows to {path}")
    return path


def load_prices(path: str | Path | None = None) -> pd.DataFrame:
    if path is None:
        path = DATA_DIR / "sample_prices.csv"
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


if __name__ == "__main__":
    save_sample_data()

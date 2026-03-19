# Energy & Commodities Quantitative Analysis

Systematic quantitative research toolkit for energy and commodity markets. Implements signal construction, time-series forecasting, and factor analysis for crude oil, natural gas, and industrial metals.

## Features

- **Price Signal Pipeline** — Rolling z-score, momentum, and mean-reversion signal generation
- **Time-Series Forecasting** — ARIMA and exponential smoothing models for price and spread forecasting
- **Factor Construction** — Cross-sectional ranking factors: carry, momentum, value, and volatility
- **Inventory Analysis** — EIA/DOE inventory deviation signals with seasonal adjustment
- **Visualization** — Interactive dashboards for signal monitoring and backtesting

## Project Structure

```
energy-commodities-quant/
├── data/                    # Sample datasets
│   └── sample_prices.csv
├── src/
│   ├── signals.py           # Signal construction (z-score, momentum, mean-reversion)
│   ├── forecasting.py       # Time-series forecasting models
│   ├── factors.py           # Cross-sectional factor construction
│   └── utils.py             # Data loading and helper functions
├── notebooks/
│   └── analysis.py          # End-to-end analysis script
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
python notebooks/analysis.py
```

## Signal Definitions

| Signal | Method | Description |
|--------|--------|-------------|
| `zscore_20d` | Rolling z-score (20-day) | Standardized deviation from rolling mean |
| `momentum_10d` | Price momentum (10-day) | Rate of change over lookback window |
| `mean_rev` | Mean-reversion | Bollinger Band-based reversion signal |
| `carry` | Roll yield | Front-month vs second-month spread |
| `vol_regime` | Volatility regime | High/low volatility classification |

## Tech Stack

- Python 3.10+
- pandas, numpy, scikit-learn, statsmodels
- matplotlib, seaborn

## Author

Mengzhen Yang — [fineart.icu](https://fineart.icu) · [GitHub](https://github.com/REALID-zz)

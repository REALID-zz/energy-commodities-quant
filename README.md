# Energy & Commodities Quantitative Research

Production-grade research toolkit for energy and commodity markets. Built for data scientists working with portfolio managers on investment signals, forecasting, and alpha generation.

## Capabilities

| Module | What it does |
|--------|-------------|
| **Signal Construction** | Rolling z-score, momentum, mean-reversion, carry, volatility regime, composite signals |
| **Time-Series Forecasting** | ARIMA, exponential smoothing, seasonal decomposition, walk-forward backtesting |
| **Cross-Sectional Factors** | Momentum / carry / volatility / value factor ranking, quantile portfolio returns |
| **LLM Research** | Sentiment analysis, NER, report summarization, structured data extraction via LLM |
| **Geospatial Analysis** | Maritime vessel tracking, port congestion, chokepoint exposure, trade flow matrices |
| **Weather & Remote Sensing** | HDD/CDD demand models, hurricane risk, satellite storage estimates, renewable generation |
| **Data Panelization** | Multi-source panel construction, technical features, forward returns, winsorization |
| **Exploratory Data Analysis** | Automated profiling, correlation analysis, anomaly detection, regime classification |
| **SQL Database** | SQLite warehouse with commodity prices, inventories, signals, weather, vessel data |
| **Streamlit Dashboard** | Interactive research dashboard: signals, factors, geospatial, weather, LLM analysis |

## Project Structure

```
energy-commodities-quant/
├── src/
│   ├── signals.py         # Trading signal construction
│   ├── forecasting.py     # Time-series forecasting & backtesting
│   ├── factors.py         # Cross-sectional factor models
│   ├── llm_research.py    # LLM-powered research (sentiment, NER, summarization)
│   ├── geospatial.py      # Maritime, transport, logistics analytics
│   ├── weather.py         # Weather/remote sensing data pipelines
│   ├── panelization.py    # Data panelization framework
│   ├── eda.py             # Exploratory data analysis toolkit
│   ├── database.py        # SQL database interface
│   └── utils.py           # Data loading & generation
├── dashboards/
│   └── app.py             # Streamlit interactive dashboard
├── notebooks/
│   └── analysis.py        # End-to-end analysis script
├── data/                  # Generated datasets
├── output/                # Charts & reports
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run full analysis pipeline
python notebooks/analysis.py

# Launch interactive dashboard
streamlit run dashboards/app.py
```

## Key Domains

- **Commodities:** WTI Crude, Brent Crude, Natural Gas, Copper, Aluminum
- **Geospatial:** Vessel tracking (AIS), port congestion, chokepoint analysis (Hormuz, Malacca, Suez)
- **Weather:** HDD/CDD demand modeling, hurricane risk, wind/solar generation
- **Alternative Data:** Satellite-derived storage estimates, LLM-extracted news sentiment

## Tech Stack

- **Core:** Python, SQL (SQLite)
- **Data:** pandas, numpy, scikit-learn, statsmodels
- **AI/LLM:** OpenAI API (GPT-4o), prompt engineering, structured extraction
- **Visualization:** matplotlib, seaborn, plotly, Streamlit
- **Infrastructure:** GitHub Actions CI/CD

## Author

Mengzhen Yang — [fineart.icu](https://fineart.icu) · [GitHub](https://github.com/REALID-zz)

"""
Weather and remote sensing data pipelines for energy markets.
Covers: temperature-driven demand models, hurricane risk, wind/solar generation,
and satellite-derived storage estimates.

Key domains from JD: weather, remote sensing.
"""

import numpy as np
import pandas as pd


def generate_weather_data(cities: list[str] | None = None,
                          start: str = "2023-01-01", end: str = "2025-12-31",
                          seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily weather data for major energy demand centers."""
    if cities is None:
        cities = ["Houston", "New_York", "Chicago", "Tokyo", "London",
                  "Shanghai", "Mumbai", "Frankfurt"]

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    records = []

    base_temps = {"Houston": 22, "New_York": 12, "Chicago": 10, "Tokyo": 16,
                  "London": 11, "Shanghai": 16, "Mumbai": 28, "Frankfurt": 10}

    for city in cities:
        base = base_temps.get(city, 15)
        for i, date in enumerate(dates):
            day_of_year = date.dayofyear
            seasonal = 12 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
            temp = base + seasonal + rng.normal(0, 4)
            wind_speed = max(0, 12 + rng.normal(0, 5))
            solar_irradiance = max(0, 5 * np.sin(np.pi * day_of_year / 365) + rng.normal(0, 0.8))
            precip = max(0, rng.exponential(3))

            records.append({
                "date": date, "city": city,
                "temperature_c": round(temp, 1),
                "wind_speed_kmh": round(wind_speed, 1),
                "solar_irradiance_kwh_m2": round(solar_irradiance, 2),
                "precipitation_mm": round(precip, 1),
            })

    return pd.DataFrame(records)


def heating_degree_days(weather: pd.DataFrame, base_temp: float = 18.0) -> pd.DataFrame:
    """Calculate Heating Degree Days (HDD) — proxy for natural gas / heating oil demand."""
    df = weather.copy()
    df["hdd"] = np.maximum(base_temp - df["temperature_c"], 0)
    return df.groupby(["date"]).agg(total_hdd=("hdd", "sum")).reset_index()


def cooling_degree_days(weather: pd.DataFrame, base_temp: float = 18.0) -> pd.DataFrame:
    """Calculate Cooling Degree Days (CDD) — proxy for electricity / power demand."""
    df = weather.copy()
    df["cdd"] = np.maximum(df["temperature_c"] - base_temp, 0)
    return df.groupby(["date"]).agg(total_cdd=("cdd", "sum")).reset_index()


def weather_demand_model(weather: pd.DataFrame, commodity: str = "natural_gas") -> pd.DataFrame:
    """Simple weather-driven demand estimation model."""
    hdd = heating_degree_days(weather)
    cdd = cooling_degree_days(weather)
    merged = hdd.merge(cdd, on="date")

    if commodity == "natural_gas":
        merged["demand_index"] = 50 + 2.5 * merged["total_hdd"] + 0.8 * merged["total_cdd"]
    elif commodity == "power":
        merged["demand_index"] = 40 + 1.2 * merged["total_hdd"] + 3.0 * merged["total_cdd"]
    else:
        merged["demand_index"] = 45 + 1.5 * merged["total_hdd"] + 1.5 * merged["total_cdd"]

    return merged


def hurricane_risk_index(wind_data: pd.DataFrame, season_months: tuple = (6, 7, 8, 9, 10, 11),
                         wind_threshold: float = 25.0) -> pd.DataFrame:
    """Estimate hurricane/tropical storm risk from wind speed anomalies in Gulf region."""
    gulf = wind_data[wind_data["city"] == "Houston"].copy()
    gulf["month"] = gulf["date"].dt.month
    gulf["in_season"] = gulf["month"].isin(season_months)
    gulf["high_wind"] = gulf["wind_speed_kmh"] > wind_threshold

    monthly = gulf.groupby(gulf["date"].dt.to_period("M")).agg(
        avg_wind=("wind_speed_kmh", "mean"),
        max_wind=("wind_speed_kmh", "max"),
        high_wind_days=("high_wind", "sum"),
        in_season=("in_season", "first"),
    ).reset_index()
    monthly["risk_score"] = monthly["high_wind_days"] * monthly["in_season"].astype(int)
    return monthly


def satellite_storage_estimate(n_tanks: int = 20, n_weeks: int = 100,
                               seed: int = 42) -> pd.DataFrame:
    """Simulate satellite-derived floating roof tank fill level estimates (remote sensing proxy)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_weeks, freq="W")
    records = []

    for tank_id in range(n_tanks):
        capacity = rng.uniform(300, 1200)  # thousand barrels
        fill = rng.uniform(0.3, 0.85)

        for week_i, date in enumerate(dates):
            fill += rng.normal(0, 0.03)
            fill = np.clip(fill, 0.05, 0.98)
            records.append({
                "date": date,
                "tank_id": f"T{tank_id:03d}",
                "location": rng.choice(["Cushing_OK", "Houston_TX", "Rotterdam_NL", "Fujairah_UAE"]),
                "capacity_kb": round(capacity, 0),
                "fill_pct": round(fill, 3),
                "estimated_volume_kb": round(capacity * fill, 0),
            })

    return pd.DataFrame(records)


def wind_solar_generation_forecast(weather: pd.DataFrame) -> pd.DataFrame:
    """Estimate renewable energy generation from weather data — impacts power/gas demand."""
    daily = weather.groupby("date").agg(
        avg_wind=("wind_speed_kmh", "mean"),
        avg_solar=("solar_irradiance_kwh_m2", "mean"),
    ).reset_index()

    daily["wind_gen_index"] = np.where(
        daily["avg_wind"] > 50, 0,  # cut-off speed
        np.minimum(daily["avg_wind"] / 30, 1.0)  # ramp to rated
    ) * 100

    daily["solar_gen_index"] = (daily["avg_solar"] / 6.0).clip(0, 1) * 100
    daily["renewable_total"] = 0.6 * daily["wind_gen_index"] + 0.4 * daily["solar_gen_index"]
    return daily

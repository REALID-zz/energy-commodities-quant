"""
Geospatial analysis for energy & commodity markets.
Covers: maritime vessel tracking, port congestion, pipeline mapping,
transport route analysis, and logistics optimization.

Key domains from JD: geospatial, maritime, transport and logistics.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from math import radians, sin, cos, sqrt, atan2


@dataclass
class Port:
    name: str
    lat: float
    lon: float
    region: str
    commodity_types: list[str]


MAJOR_ENERGY_PORTS = [
    Port("Ras Tanura", 26.644, 50.161, "Middle East", ["Crude Oil"]),
    Port("Fujairah", 25.112, 56.336, "Middle East", ["Crude Oil", "Fuel Oil"]),
    Port("Rotterdam", 51.905, 4.465, "Europe", ["Crude Oil", "LNG", "Products"]),
    Port("Houston", 29.760, -95.370, "Americas", ["Crude Oil", "LNG", "Products"]),
    Port("Singapore", 1.264, 103.822, "Asia", ["Crude Oil", "Fuel Oil", "LNG"]),
    Port("Ningbo-Zhoushan", 29.868, 121.544, "Asia", ["Crude Oil", "Iron Ore", "LNG"]),
    Port("Qingdao", 36.067, 120.383, "Asia", ["Crude Oil", "Iron Ore"]),
    Port("Jamnagar", 22.471, 70.058, "Asia", ["Crude Oil", "Products"]),
    Port("Corpus Christi", 27.801, -97.397, "Americas", ["Crude Oil", "LNG"]),
    Port("Sabine Pass", 29.736, -93.856, "Americas", ["LNG"]),
]


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two points in kilometers."""
    R = 6371
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def generate_vessel_tracks(n_vessels: int = 50, n_days: int = 30,
                           seed: int = 42) -> pd.DataFrame:
    """Generate synthetic AIS-like vessel tracking data."""
    rng = np.random.default_rng(seed)
    vessel_types = ["VLCC", "Suezmax", "Aframax", "LNG Carrier", "Product Tanker"]
    records = []

    for v in range(n_vessels):
        origin = rng.choice(MAJOR_ENERGY_PORTS)
        dest = rng.choice([p for p in MAJOR_ENERGY_PORTS if p.name != origin.name])
        vessel_type = rng.choice(vessel_types)
        speed_knots = rng.uniform(10, 16)
        cargo_kb = rng.uniform(500, 2000) if "VLCC" in vessel_type else rng.uniform(100, 800)

        for day in range(n_days):
            t = day / n_days
            lat = origin.lat + (dest.lat - origin.lat) * t + rng.normal(0, 0.3)
            lon = origin.lon + (dest.lon - origin.lon) * t + rng.normal(0, 0.3)
            status = "loading" if t < 0.05 else ("discharging" if t > 0.95 else "in transit")

            records.append({
                "vessel_id": f"V{v:04d}",
                "vessel_type": vessel_type,
                "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(days=day),
                "lat": lat,
                "lon": lon,
                "speed_knots": speed_knots + rng.normal(0, 1),
                "origin": origin.name,
                "destination": dest.name,
                "cargo_kb": cargo_kb,
                "status": status,
            })

    return pd.DataFrame(records)


def port_congestion_index(vessel_data: pd.DataFrame, port: Port,
                          radius_km: float = 50) -> pd.DataFrame:
    """Calculate daily port congestion based on vessel density within radius."""
    results = []
    for date, group in vessel_data.groupby("timestamp"):
        distances = group.apply(
            lambda r: haversine_distance(r["lat"], r["lon"], port.lat, port.lon), axis=1
        )
        nearby = group[distances < radius_km]
        results.append({
            "date": date,
            "port": port.name,
            "vessels_nearby": len(nearby),
            "total_cargo_kb": nearby["cargo_kb"].sum(),
            "avg_wait_proxy": len(nearby) / max(1, len(nearby[nearby["status"] != "in transit"])),
        })
    return pd.DataFrame(results)


def trade_flow_matrix(vessel_data: pd.DataFrame) -> pd.DataFrame:
    """Build origin-destination trade flow matrix from vessel data."""
    flows = vessel_data.groupby(["origin", "destination"]).agg(
        voyage_count=("vessel_id", "nunique"),
        total_cargo_kb=("cargo_kb", "sum"),
        avg_cargo_kb=("cargo_kb", "mean"),
    ).reset_index()
    return flows.sort_values("total_cargo_kb", ascending=False)


def route_distance_matrix() -> pd.DataFrame:
    """Calculate pairwise distances between all major energy ports."""
    ports = MAJOR_ENERGY_PORTS
    rows = []
    for p1 in ports:
        for p2 in ports:
            if p1.name != p2.name:
                dist = haversine_distance(p1.lat, p1.lon, p2.lat, p2.lon)
                rows.append({"origin": p1.name, "destination": p2.name,
                             "distance_km": dist, "est_days_vlcc": dist / (14 * 24 * 1.852)})
    return pd.DataFrame(rows)


def chokepoint_exposure(vessel_data: pd.DataFrame) -> pd.DataFrame:
    """Estimate vessel exposure to major maritime chokepoints."""
    chokepoints = {
        "Strait of Hormuz": (26.5, 56.5, 100),
        "Strait of Malacca": (2.5, 101.5, 150),
        "Suez Canal": (30.5, 32.3, 50),
        "Panama Canal": (9.1, -79.7, 30),
        "Bosphorus": (41.1, 29.1, 20),
    }
    results = []
    for name, (lat, lon, radius_km) in chokepoints.items():
        distances = vessel_data.apply(
            lambda r: haversine_distance(r["lat"], r["lon"], lat, lon), axis=1
        )
        transits = vessel_data[distances < radius_km]
        results.append({
            "chokepoint": name,
            "total_transits": len(transits),
            "unique_vessels": transits["vessel_id"].nunique(),
            "total_cargo_kb": transits["cargo_kb"].sum(),
        })
    return pd.DataFrame(results)

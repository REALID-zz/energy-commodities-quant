"""
SQL database interface for commodity data storage and retrieval.
Uses SQLite for local development; structure maps to production databases
(Snowflake, PostgreSQL, etc.).

Key requirement from JD: Python and SQL.
"""

import sqlite3
from pathlib import Path

import pandas as pd


DB_PATH = Path(__file__).resolve().parent.parent / "data" / "commodities.db"


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    if db_path is None:
        db_path = DB_PATH
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path))


def init_schema(conn: sqlite3.Connection):
    """Create core tables for commodity data warehouse."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS prices (
            date       TEXT NOT NULL,
            commodity  TEXT NOT NULL,
            open       REAL,
            high       REAL,
            low        REAL,
            close      REAL NOT NULL,
            volume     REAL,
            PRIMARY KEY (date, commodity)
        );

        CREATE TABLE IF NOT EXISTS inventories (
            date       TEXT NOT NULL,
            commodity  TEXT NOT NULL,
            region     TEXT,
            volume_kb  REAL NOT NULL,
            change_kb  REAL,
            source     TEXT,
            PRIMARY KEY (date, commodity, region)
        );

        CREATE TABLE IF NOT EXISTS signals (
            date       TEXT NOT NULL,
            commodity  TEXT NOT NULL,
            signal_name TEXT NOT NULL,
            value      REAL NOT NULL,
            PRIMARY KEY (date, commodity, signal_name)
        );

        CREATE TABLE IF NOT EXISTS weather (
            date       TEXT NOT NULL,
            city       TEXT NOT NULL,
            temp_c     REAL,
            wind_kmh   REAL,
            solar_kwh  REAL,
            precip_mm  REAL,
            hdd        REAL,
            cdd        REAL,
            PRIMARY KEY (date, city)
        );

        CREATE TABLE IF NOT EXISTS vessel_tracking (
            timestamp  TEXT NOT NULL,
            vessel_id  TEXT NOT NULL,
            vessel_type TEXT,
            lat        REAL,
            lon        REAL,
            speed_knots REAL,
            origin     TEXT,
            destination TEXT,
            cargo_kb   REAL,
            status     TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_prices_commodity ON prices(commodity);
        CREATE INDEX IF NOT EXISTS idx_prices_date ON prices(date);
        CREATE INDEX IF NOT EXISTS idx_signals_date ON signals(date);
        CREATE INDEX IF NOT EXISTS idx_vessel_ts ON vessel_tracking(timestamp);
    """)
    conn.commit()


def ingest_prices(conn: sqlite3.Connection, df: pd.DataFrame):
    """Load price DataFrame into database."""
    long = df.reset_index().melt(
        id_vars=[df.index.name or "index"],
        var_name="commodity",
        value_name="close",
    ).rename(columns={df.index.name or "index": "date"})
    long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y-%m-%d")
    long.to_sql("prices", conn, if_exists="replace", index=False)
    conn.commit()


def ingest_signals(conn: sqlite3.Connection, signals: pd.DataFrame):
    """Load signal DataFrame (columns: date, commodity, signal_name, value)."""
    signals.to_sql("signals", conn, if_exists="replace", index=False)
    conn.commit()


def query_prices(conn: sqlite3.Connection, commodity: str | None = None,
                 start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    """Query prices with optional filters."""
    sql = "SELECT date, commodity, close FROM prices WHERE 1=1"
    params = []

    if commodity:
        sql += " AND commodity = ?"
        params.append(commodity)
    if start_date:
        sql += " AND date >= ?"
        params.append(start_date)
    if end_date:
        sql += " AND date <= ?"
        params.append(end_date)

    sql += " ORDER BY date, commodity"
    return pd.read_sql_query(sql, conn, params=params, parse_dates=["date"])


def query_latest_signals(conn: sqlite3.Connection, n_days: int = 5) -> pd.DataFrame:
    """Get the most recent signals across all commodities."""
    sql = """
        SELECT s.date, s.commodity, s.signal_name, s.value
        FROM signals s
        WHERE s.date >= (SELECT MAX(date) FROM signals) - ?
        ORDER BY s.date DESC, s.commodity, s.signal_name
    """
    return pd.read_sql_query(sql, conn, params=[n_days])


def query_cross_sectional_rank(conn: sqlite3.Connection, signal_name: str,
                                date: str) -> pd.DataFrame:
    """Rank commodities by a specific signal on a given date."""
    sql = """
        SELECT commodity, value,
               RANK() OVER (ORDER BY value DESC) as rank,
               PERCENT_RANK() OVER (ORDER BY value) as pct_rank
        FROM signals
        WHERE signal_name = ? AND date = ?
        ORDER BY value DESC
    """
    return pd.read_sql_query(sql, conn, params=[signal_name, date])


def query_inventory_vs_seasonal(conn: sqlite3.Connection, commodity: str) -> pd.DataFrame:
    """Compare current inventory levels to 5-year seasonal average."""
    sql = """
        WITH seasonal AS (
            SELECT
                CAST(strftime('%j', date) AS INTEGER) as day_of_year,
                AVG(volume_kb) as avg_volume,
                MIN(volume_kb) as min_volume,
                MAX(volume_kb) as max_volume
            FROM inventories
            WHERE commodity = ?
            GROUP BY day_of_year
        )
        SELECT i.date, i.volume_kb as current,
               s.avg_volume as seasonal_avg,
               s.min_volume as seasonal_min,
               s.max_volume as seasonal_max,
               i.volume_kb - s.avg_volume as vs_average
        FROM inventories i
        JOIN seasonal s ON CAST(strftime('%j', i.date) AS INTEGER) = s.day_of_year
        WHERE i.commodity = ?
        ORDER BY i.date
    """
    return pd.read_sql_query(sql, conn, params=[commodity, commodity])


def setup_demo_db(prices_df: pd.DataFrame) -> sqlite3.Connection:
    """Initialize database with demo data for testing."""
    conn = get_connection()
    init_schema(conn)
    ingest_prices(conn, prices_df)
    return conn

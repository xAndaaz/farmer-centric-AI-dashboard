"""Local mandi price data (Agmarknet-style CSV snapshot).

Prices are in Rs per quintal (100 kg). The bundled CSV is a single-day
snapshot, so the page shows a snapshot comparison (where is the price
highest today?), not a time trend.
"""
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

COLUMN_RENAMES = {
    # The API export URL-encodes spaces in column names
    "Min_x0020_Price": "Min_Price",
    "Max_x0020_Price": "Max_Price",
    "Modal_x0020_Price": "Modal_Price",
}
PRICE_COLS = ["Min_Price", "Max_Price", "Modal_Price"]


def clean_market_df(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns, fix types, drop unusable rows. Pure function."""
    df = df.rename(columns=COLUMN_RENAMES).copy()

    for col in ("State", "District", "Market", "Commodity", "Variety", "Grade"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    for col in PRICE_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Arrival_Date" in df.columns:
        df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], format="%d-%m-%Y", errors="coerce")

    # A modal price of 0 / missing is a data-entry gap, not a real price
    if "Modal_Price" in df.columns:
        df = df[df["Modal_Price"].notna() & (df["Modal_Price"] > 0)]
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_market_data(file_name: str = "market_prices.csv") -> pd.DataFrame:
    """Load and clean the CSV from /data. Returns an empty frame if missing."""
    path = DATA_DIR / file_name
    try:
        return clean_market_df(pd.read_csv(path))
    except FileNotFoundError:
        st.error(f"Data file not found: {path}")
    except Exception as e:
        st.error(f"Could not read market data: {e}")
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Aggregations
# ---------------------------------------------------------------------------
def commodities(df: pd.DataFrame) -> List[str]:
    return sorted(df["Commodity"].unique().tolist())


def states_for(df: pd.DataFrame, commodity: str) -> List[str]:
    return sorted(df.loc[df["Commodity"] == commodity, "State"].unique().tolist())


def filter_prices(df: pd.DataFrame, commodity: str, state: Optional[str] = None) -> pd.DataFrame:
    out = df[df["Commodity"] == commodity]
    if state:
        out = out[out["State"] == state]
    return out


def top_markets(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Average modal price per market (a market can list several varieties/grades)."""
    g = (
        df.groupby(["Market", "State"], as_index=False)["Modal_Price"]
        .mean()
        .sort_values("Modal_Price", ascending=False)
        .head(n)
    )
    g["Label"] = g["Market"] + " (" + g["State"] + ")"
    g["Modal_Price"] = g["Modal_Price"].round(0)
    return g.reset_index(drop=True)


def state_averages(df: pd.DataFrame) -> pd.DataFrame:
    g = (
        df.groupby("State", as_index=False)
        .agg(Avg_Modal_Price=("Modal_Price", "mean"), Markets=("Market", "nunique"))
        .sort_values("Avg_Modal_Price", ascending=False)
    )
    g["Avg_Modal_Price"] = g["Avg_Modal_Price"].round(0)
    return g.reset_index(drop=True)

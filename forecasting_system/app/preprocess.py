"""
preprocess.py — Data loading, cleaning, and feature engineering
"""

import pandas as pd
import numpy as np
import holidays
import warnings
warnings.filterwarnings("ignore")


def load_and_prepare(filepath: str) -> pd.DataFrame:
    """Load raw Excel, handle missing dates, engineer features."""
    df = pd.read_excel(filepath)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.rename(columns={"Total": "Sales"})
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)

    # ── Resample each state to weekly frequency (fill gaps) ──────────────
    all_states = []
    for state, grp in df.groupby("State"):
        grp = grp.set_index("Date")[["Sales"]].copy()
        grp = grp.resample("W").mean()          # weekly buckets
        grp["Sales"] = grp["Sales"].interpolate(method="time")
        grp["Sales"] = grp["Sales"].ffill().bfill()
        grp["State"] = state
        all_states.append(grp)

    df = pd.concat(all_states).reset_index()
    df = df.rename(columns={"index": "Date"})

    # ── Calendar features ─────────────────────────────────────────────────
    df["day_of_week"] = df["Date"].dt.dayofweek
    df["month"]       = df["Date"].dt.month
    df["quarter"]     = df["Date"].dt.quarter
    df["week"]        = df["Date"].dt.isocalendar().week.astype(int)
    df["year"]        = df["Date"].dt.year

    # US federal holidays flag
    us_hols = holidays.US()
    df["holiday"] = df["Date"].isin(us_hols).astype(int)

    # ── Lag features (per state, no leakage) ──────────────────────────────
    for lag in [1, 2, 4, 8]:            # weeks
        df[f"lag_{lag}w"] = df.groupby("State")["Sales"].shift(lag)

    # ── Rolling statistics ────────────────────────────────────────────────
    def _roll(series, window):
        return series.shift(1).rolling(window, min_periods=1)

    for w in [4, 8, 13]:
        df[f"roll_mean_{w}w"] = df.groupby("State")["Sales"].transform(
            lambda s: _roll(s, w).mean()
        )
        df[f"roll_std_{w}w"] = df.groupby("State")["Sales"].transform(
            lambda s: _roll(s, w).std()
        )

    # ── State label encoding ──────────────────────────────────────────────
    states = sorted(df["State"].unique())
    state_map = {s: i for i, s in enumerate(states)}
    df["state_enc"] = df["State"].map(state_map)

    df = df.dropna()
    df = df.sort_values(["State", "Date"]).reset_index(drop=True)
    return df, state_map


FEATURE_COLS = [
    "lag_1w", "lag_2w", "lag_4w", "lag_8w",
    "roll_mean_4w", "roll_mean_8w", "roll_mean_13w",
    "roll_std_4w",  "roll_std_8w",
    "day_of_week", "month", "quarter", "week", "year",
    "holiday", "state_enc",
]
TARGET_COL = "Sales"

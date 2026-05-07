"""
main.py — FastAPI service exposing forecast endpoints
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
import joblib
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from preprocess import load_and_prepare, FEATURE_COLS

# ── Bootstrap ─────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "../data/Forecasting.xlsx")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "../saved_models")
XGB_PATH    = os.path.join(MODELS_DIR, "xgb.pkl")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model_per_state.csv")

app = FastAPI(
    title="Sales Forecasting API",
    description=(
        "End-to-end time-series forecasting for US state-level weekly beverage sales. "
        "Trains XGBoost, Prophet, SARIMA, and LSTM. Serves 8-week forecasts per state."
    ),
    version="1.0.0",
)

# Lazy-loaded globals
_df = None
_xgb_model = None
_best_model_df = None
_state_map = None


def get_data():
    global _df, _state_map
    if _df is None:
        _df, _state_map = load_and_prepare(DATA_PATH)
    return _df, _state_map


def get_xgb():
    global _xgb_model
    if _xgb_model is None and os.path.exists(XGB_PATH):
        _xgb_model = joblib.load(XGB_PATH)
    return _xgb_model


def get_best_models():
    global _best_model_df
    if _best_model_df is None and os.path.exists(BEST_MODEL_PATH):
        _best_model_df = pd.read_csv(BEST_MODEL_PATH)
    return _best_model_df


# ── Schemas ────────────────────────────────────────────────────────────────
class ForecastRequest(BaseModel):
    state: str
    forecast_weeks: Optional[int] = 8


class ForecastResponse(BaseModel):
    state: str
    model_used: str
    forecast_weeks: int
    predictions: List[dict]


# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    return {"status": "✅ Forecast API is running", "docs": "/docs"}


@app.get("/states", tags=["Info"])
def list_states():
    """List all available states in the dataset."""
    df, _ = get_data()
    return {"states": sorted(df["State"].unique().tolist())}


@app.get("/model-comparison", tags=["Info"])
def model_comparison():
    """Returns best model per state after training."""
    bm = get_best_models()
    if bm is None:
        raise HTTPException(
            status_code=404,
            detail="Model comparison not found. Run train.py first."
        )
    return bm.to_dict(orient="records")


@app.post("/forecast", response_model=ForecastResponse, tags=["Forecast"])
def forecast(req: ForecastRequest):
    """
    Return next N weeks of sales forecast for a given state.
    Uses XGBoost by default (fastest). Falls back gracefully.
    """
    df, state_map = get_data()
    state = req.state.strip()
    forecast_weeks = max(1, min(req.forecast_weeks or 8, 52))

    if state not in df["State"].values:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found.")

    model = get_xgb()
    if model is None:
        raise HTTPException(status_code=503, detail="XGBoost model not loaded. Run train.py.")

    # Seed with last known row for this state
    state_df = df[df["State"] == state].sort_values("Date").copy()
    last_row  = state_df.iloc[[-1]].copy()
    last_date = last_row["Date"].values[0]
    state_enc = state_map.get(state, 0)

    predictions = []
    current = last_row.copy()

    for i in range(1, forecast_weeks + 1):
        next_date = pd.Timestamp(last_date) + pd.Timedelta(weeks=i)
        row = current.copy()
        row["Date"]       = next_date
        row["day_of_week"]= next_date.dayofweek
        row["month"]      = next_date.month
        row["quarter"]    = next_date.quarter
        row["week"]       = next_date.isocalendar()[1]
        row["year"]       = next_date.year
        row["state_enc"]  = state_enc

        # Roll forward lags using prior prediction
        if i > 0:
            row["lag_1w"] = current["Sales"].values[0]
        if i > 1:
            row["lag_2w"] = predictions[-2]["sales"] if len(predictions) >= 2 else current["lag_1w"].values[0]

        pred_val = float(model.predict(row[FEATURE_COLS])[0])
        pred_val = max(0, pred_val)  # no negative sales

        predictions.append({
            "week": i,
            "date": str(next_date.date()),
            "sales": round(pred_val, 2),
        })

        # Update current row for next iteration
        current = row.copy()
        current["Sales"] = pred_val

    return ForecastResponse(
        state=state,
        model_used="XGBoost",
        forecast_weeks=forecast_weeks,
        predictions=predictions,
    )


@app.get("/forecast/{state}", tags=["Forecast"])
def forecast_get(state: str, weeks: int = 8):
    """GET version of the forecast endpoint for quick browser testing."""
    return forecast(ForecastRequest(state=state, forecast_weeks=weeks))

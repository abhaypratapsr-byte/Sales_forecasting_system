"""
train_prophet.py — Facebook Prophet per-state model
"""

import pandas as pd
import numpy as np
import joblib
import os
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_prophet(df, save_dir="../saved_models/prophet", forecast_weeks=8):
    os.makedirs(save_dir, exist_ok=True)
    all_metrics = []
    models = {}

    states = sorted(df["State"].unique())
    print(f"[Prophet] Training {len(states)} state models …")

    for state in states:
        sdf = df[df["State"] == state][["Date", "Sales"]].copy()
        sdf = sdf.rename(columns={"Date": "ds", "Sales": "y"})
        sdf = sdf.sort_values("ds").reset_index(drop=True)

        # Time split
        cutoff = sdf["ds"].max() - pd.Timedelta(weeks=forecast_weeks)
        train = sdf[sdf["ds"] <= cutoff]
        test  = sdf[sdf["ds"] >  cutoff]

        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10,
        )
        m.fit(train)

        future  = m.make_future_dataframe(periods=forecast_weeks, freq="W")
        forecast = m.predict(future)

        preds = forecast[forecast["ds"].isin(test["ds"])]["yhat"].values
        if len(preds) == 0 or len(test) == 0:
            continue

        actual = test["y"].values[:len(preds)]
        mae  = mean_absolute_error(actual, preds)
        rmse = np.sqrt(mean_squared_error(actual, preds))
        r2   = r2_score(actual, preds) if len(actual) > 1 else float("nan")
        all_metrics.append({"State": state, "MAE": mae, "RMSE": rmse, "R2": r2})

        joblib.dump(m, f"{save_dir}/{state.replace(' ', '_')}_prophet.pkl")
        models[state] = m

    metrics_df = pd.DataFrame(all_metrics)
    avg = metrics_df[["MAE", "RMSE", "R2"]].mean()
    print(f"[Prophet] Avg MAE={avg['MAE']:.0f}  RMSE={avg['RMSE']:.0f}  R²={avg['R2']:.4f}")
    return models, metrics_df

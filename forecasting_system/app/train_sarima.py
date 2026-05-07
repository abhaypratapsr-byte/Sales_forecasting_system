"""
train_sarima.py — SARIMA per-state model (auto-order selection)
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")


def train_sarima(df, save_dir="../saved_models/sarima", forecast_weeks=8):
    os.makedirs(save_dir, exist_ok=True)
    all_metrics = []
    models = {}

    states = sorted(df["State"].unique())
    print(f"[SARIMA] Training {len(states)} state models …")

    for state in states:
        sdf = (
            df[df["State"] == state][["Date", "Sales"]]
            .sort_values("Date")
            .set_index("Date")
        )

        # Weekly frequency
        sdf = sdf.asfreq("W")
        sdf["Sales"] = sdf["Sales"].interpolate(method="time")

        cutoff = sdf.index.max() - pd.Timedelta(weeks=forecast_weeks)
        train = sdf[sdf.index <= cutoff]
        test  = sdf[sdf.index >  cutoff]

        try:
            # SARIMA(1,1,1)(1,1,1)[52]  —  weekly seasonality period 52
            model = SARIMAX(
                train["Sales"],
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            result = model.fit(disp=False, maxiter=100)

            forecast_obj = result.get_forecast(steps=len(test))
            preds = forecast_obj.predicted_mean.values

            actual = test["Sales"].values[:len(preds)]
            mae  = mean_absolute_error(actual, preds)
            rmse = np.sqrt(mean_squared_error(actual, preds))
            r2   = r2_score(actual, preds) if len(actual) > 1 else float("nan")
            all_metrics.append({"State": state, "MAE": mae, "RMSE": rmse, "R2": r2})

            joblib.dump(result, f"{save_dir}/{state.replace(' ', '_')}_sarima.pkl")
            models[state] = result

        except Exception as e:
            print(f"  [SARIMA] {state}: skipped ({e})")

    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        avg = metrics_df[["MAE", "RMSE", "R2"]].mean()
        print(f"[SARIMA] Avg MAE={avg['MAE']:.0f}  RMSE={avg['RMSE']:.0f}  R²={avg['R2']:.4f}")
        return models, metrics_df

    return models, pd.DataFrame()

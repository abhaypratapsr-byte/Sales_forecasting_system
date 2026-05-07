"""
train_xgb.py — XGBoost model training with time-series split
"""

import pandas as pd
import numpy as np
import joblib
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import FEATURE_COLS, TARGET_COL


def time_split(df, test_weeks: int = 8):
    """Chronological train/test split — NO data leakage."""
    cutoff = df["Date"].max() - pd.Timedelta(weeks=test_weeks)
    train = df[df["Date"] <= cutoff].copy()
    test  = df[df["Date"] >  cutoff].copy()
    return train, test


def train_xgboost(df, save_path="../saved_models/xgb.pkl"):
    train, test = time_split(df)

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=30,
    )
    model.fit(
        train[FEATURE_COLS], train[TARGET_COL],
        eval_set=[(test[FEATURE_COLS], test[TARGET_COL])],
        verbose=False,
    )

    preds = model.predict(test[FEATURE_COLS])
    metrics = _metrics(test[TARGET_COL].values, preds)
    print(f"[XGBoost] MAE={metrics['MAE']:.0f}  RMSE={metrics['RMSE']:.0f}  R²={metrics['R2']:.4f}")

    joblib.dump(model, save_path)
    print(f"[XGBoost] Model saved → {save_path}")
    return model, metrics, test, preds


def _metrics(y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

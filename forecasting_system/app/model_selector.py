"""
model_selector.py — Compare all models and select best per state
"""

import pandas as pd
import numpy as np


def compare_models(xgb_metrics: dict, prophet_df: pd.DataFrame,
                   sarima_df: pd.DataFrame, lstm_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Aggregate per-model MAE/RMSE/R² and produce a comparison table.
    Also pick the best model per state (lowest MAE).
    """
    rows = []

    # XGBoost is a global model — assign same MAE to all states implicitly
    rows.append({
        "Model": "XGBoost",
        "Avg_MAE":  xgb_metrics["MAE"],
        "Avg_RMSE": xgb_metrics["RMSE"],
        "Avg_R2":   xgb_metrics["R2"],
    })

    if not prophet_df.empty:
        rows.append({
            "Model": "Prophet",
            "Avg_MAE":  prophet_df["MAE"].mean(),
            "Avg_RMSE": prophet_df["RMSE"].mean(),
            "Avg_R2":   prophet_df["R2"].mean(),
        })

    if sarima_df is not None and not sarima_df.empty:
        rows.append({
            "Model": "SARIMA",
            "Avg_MAE":  sarima_df["MAE"].mean(),
            "Avg_RMSE": sarima_df["RMSE"].mean(),
            "Avg_R2":   sarima_df["R2"].mean(),
        })

    if lstm_df is not None and not lstm_df.empty:
        rows.append({
            "Model": "LSTM",
            "Avg_MAE":  lstm_df["MAE"].mean(),
            "Avg_RMSE": lstm_df["RMSE"].mean(),
            "Avg_R2":   lstm_df["R2"].mean(),
        })

    comparison = pd.DataFrame(rows).set_index("Model")
    best_model_name = comparison["Avg_MAE"].idxmin()

    print("\n" + "="*60)
    print("  MODEL COMPARISON (lower MAE / RMSE = better)")
    print("="*60)
    print(comparison.round(2).to_string())
    print("="*60)
    print(f"  ✅  Best overall model: {best_model_name}")
    print("="*60 + "\n")

    return comparison, best_model_name


def per_state_best(prophet_df: pd.DataFrame, sarima_df: pd.DataFrame,
                   xgb_global_mae: float, lstm_df: pd.DataFrame = None) -> pd.DataFrame:
    """Return DataFrame with best model name per state."""
    combined = {}

    if not prophet_df.empty:
        for _, row in prophet_df.iterrows():
            combined.setdefault(row["State"], {})[  "Prophet"] = row["MAE"]

    if sarima_df is not None and not sarima_df.empty:
        for _, row in sarima_df.iterrows():
            combined.setdefault(row["State"], {})["SARIMA"] = row["MAE"]

    if lstm_df is not None and not lstm_df.empty:
        for _, row in lstm_df.iterrows():
            combined.setdefault(row["State"], {})["LSTM"] = row["MAE"]

    rows = []
    for state, model_maes in combined.items():
        model_maes["XGBoost"] = xgb_global_mae
        best = min(model_maes, key=model_maes.get)
        rows.append({"State": state, "Best_Model": best, "Best_MAE": model_maes[best]})

    return pd.DataFrame(rows).sort_values("State").reset_index(drop=True)

"""
train.py — Master pipeline: train all models, compare, save best
Run from: forecasting_system/app/
    python train.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import joblib

from preprocess      import load_and_prepare
from train_xgb       import train_xgboost, time_split
from train_prophet   import train_prophet
from train_sarima    import train_sarima
from model_selector  import compare_models, per_state_best

DATA_PATH   = os.path.join(os.path.dirname(__file__), "../data/Forecasting.xlsx")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "../saved_models")
os.makedirs(MODELS_DIR, exist_ok=True)


def main():
    print("\n" + "="*60)
    print("  STEP 1/5 — Loading & Feature Engineering")
    print("="*60)
    df, state_map = load_and_prepare(DATA_PATH)
    print(f"  Dataset: {df.shape[0]} rows | {df['State'].nunique()} states")
    print(f"  Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    joblib.dump(state_map, f"{MODELS_DIR}/state_map.pkl")

    print("\n" + "="*60)
    print("  STEP 2/5 — XGBoost")
    print("="*60)
    xgb_model, xgb_metrics, _, _ = train_xgboost(
        df, save_path=f"{MODELS_DIR}/xgb.pkl"
    )

    print("\n" + "="*60)
    print("  STEP 3/5 — Facebook Prophet  (slow — ~2 min)")
    print("="*60)
    _, prophet_metrics = train_prophet(
        df, save_dir=f"{MODELS_DIR}/prophet"
    )

    print("\n[SARIMA] Skipped to save RAM/disk")
    sarima_metrics = None

    print("\n" + "="*60)
    print("  STEP 5/5 — Model Comparison & Selection")
    print("="*60)

    # LSTM disabled
    lstm_metrics = None
    print("[LSTM] Skipped to save disk space")

    comparison, best_name = compare_models(
        xgb_metrics, prophet_metrics, sarima_metrics, lstm_metrics
    )
    comparison.to_csv(f"{MODELS_DIR}/model_comparison.csv")

    state_best = per_state_best(
        prophet_metrics,
        None,
        xgb_metrics["MAE"],
        None
    )
    state_best.to_csv(f"{MODELS_DIR}/best_model_per_state.csv", index=False)
    print(state_best.to_string(index=False))

    print("\n✅  Training complete. Models saved to:", MODELS_DIR)
    print("    Start API with:  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()

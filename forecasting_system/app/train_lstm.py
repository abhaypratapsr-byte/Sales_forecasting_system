"""
train_lstm.py — LSTM deep learning model for multi-state forecasting
"""

import pandas as pd
import numpy as np
import joblib
import os
import warnings
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def _build_sequences(series: np.ndarray, lookback: int = 13):
    """Create (X, y) sliding window sequences."""
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback: i])
        y.append(series[i])
    return np.array(X), np.array(y)


def train_lstm(df, save_dir="../saved_models/lstm", forecast_weeks=8, lookback=13):
    os.makedirs(save_dir, exist_ok=True)
    all_metrics = []

    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        print("[LSTM] TensorFlow not installed — skipping LSTM model.")
        return None, pd.DataFrame()

    states = sorted(df["State"].unique())
    print(f"[LSTM] Training {len(states)} state models …")

    # ── Build a single shared model on ALL states concatenated ────────────
    # Gather normalised sequences from all states
    all_X_train, all_y_train = [], []
    test_data_by_state = {}
    scalers = {}

    for state in states:
        sdf = (
            df[df["State"] == state][["Date", "Sales"]]
            .sort_values("Date")["Sales"]
            .values.astype(float)
        )
        cutoff_idx = max(0, len(sdf) - forecast_weeks)
        train_vals = sdf[:cutoff_idx]
        test_vals  = sdf[cutoff_idx - lookback:]   # need lookback context

        scaler = MinMaxScaler()
        train_scaled = scaler.fit_transform(train_vals.reshape(-1, 1)).flatten()
        scalers[state] = scaler

        X_tr, y_tr = _build_sequences(train_scaled, lookback)
        all_X_train.append(X_tr)
        all_y_train.append(y_tr)

        test_data_by_state[state] = {
            "test_vals": test_vals,
            "cutoff_idx": cutoff_idx,
            "sdf_len": len(sdf),
        }

    X_train = np.concatenate(all_X_train)[..., np.newaxis]   # (N, lookback, 1)
    y_train = np.concatenate(all_y_train)

    # ── Architecture ──────────────────────────────────────────────────────
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")

    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=64,
        validation_split=0.1,
        callbacks=[es],
        verbose=0,
    )

    # ── Per-state evaluation ──────────────────────────────────────────────
    for state in states:
        scaler = scalers[state]
        info   = test_data_by_state[state]
        vals   = info["test_vals"]

        # Scale using this state's scaler
        vals_scaled = scaler.transform(vals.reshape(-1, 1)).flatten()

        preds_scaled = []
        window = vals_scaled[:lookback].copy()
        for _ in range(forecast_weeks):
            x = window[-lookback:][np.newaxis, :, np.newaxis]
            p = model.predict(x, verbose=0)[0, 0]
            preds_scaled.append(p)
            window = np.append(window, p)

        preds  = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1)).flatten()
        actual = vals[lookback:]  # the future part

        if len(actual) < 1 or len(preds) < 1:
            continue
        n = min(len(actual), len(preds))
        mae  = mean_absolute_error(actual[:n], preds[:n])
        rmse = np.sqrt(mean_squared_error(actual[:n], preds[:n]))
        r2   = r2_score(actual[:n], preds[:n]) if n > 1 else float("nan")
        all_metrics.append({"State": state, "MAE": mae, "RMSE": rmse, "R2": r2})

    model.save(f"{save_dir}/lstm_model.h5")
    joblib.dump(scalers, f"{save_dir}/lstm_scalers.pkl")
    print(f"[LSTM] Model saved → {save_dir}/lstm_model.h5")

    metrics_df = pd.DataFrame(all_metrics)
    if not metrics_df.empty:
        avg = metrics_df[["MAE", "RMSE", "R2"]].mean()
        print(f"[LSTM] Avg MAE={avg['MAE']:.0f}  RMSE={avg['RMSE']:.0f}  R²={avg['R2']:.4f}")

    return model, metrics_df, scalers

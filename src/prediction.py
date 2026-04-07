# trainer.py (prediction.py)
# -*- coding: utf-8 -*-

"""
Train one LSTM per CSV and save model + scaler + meta.
Outputs:
  models/<symbol>/model.h5
  models/<symbol>/scaler.pkl
  models/<symbol>/meta.json
"""

import os
import json
import math
import joblib
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

# ---------- CONFIG ----------
# ---------- CONFIG (Relative Paths) ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FOLDER = os.path.join(BASE_DIR, "data")
OUT_FOLDER = os.path.join(BASE_DIR, "models")
WINDOW = 30
TEST_DAYS = 30
EPOCHS = 50
BATCH_SIZE = 32
VERBOSE = 0  # set 1 if you want training logs
EARLY_STOPPING = True
# ----------------------------

os.makedirs(OUT_FOLDER, exist_ok=True)

def build_model(window):
    model = Sequential()
    model.add(LSTM(units=50, activation='tanh', return_sequences=True, input_shape=(window, 1)))
    model.add(LSTM(units=50, activation='tanh'))
    model.add(Dense(units=1))
    model.compile(optimizer='adam', loss='mse')
    return model

def prepare_data(df, window, test_days):
    """
    df: DataFrame with 'date' and 'close' sorted by date ascending
    returns: train_df, test_df, scaler, X_train, y_train
    """
    df = df[['date', 'close']].copy()
    df.index = pd.to_datetime(df['date'])
    
    # split
    train_df = df[:len(df) - test_days]
    test_df = df[len(df) - test_days:]
    
    training_set = train_df['close'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1)).fit(training_set)
    training_set_scaled = scaler.transform(training_set)
    
    X_train, y_train = [], []
    for i in range(window, len(training_set_scaled)):
        X_train.append(training_set_scaled[i-window:i, 0])
        y_train.append(training_set_scaled[i, 0])
    
    X_train = np.array(X_train).reshape(-1, window, 1)
    y_train = np.array(y_train)
    
    return train_df, test_df, scaler, X_train, y_train

def eval_on_test(df, scaler, model, window, test_days):
    # prepare inputs for test predictions
    test_df = df[len(df) - test_days:]
    inputs = df['close'][len(df) - len(test_df) - window:].values.reshape(-1, 1)
    inputs_scaled = scaler.transform(inputs)
    
    X_test = []
    for i in range(window, window + len(test_df)):
        X_test.append(inputs_scaled[i-window:i, 0])
    
    X_test = np.array(X_test).reshape(-1, window, 1)
    preds_scaled = model.predict(X_test)
    preds = scaler.inverse_transform(preds_scaled).flatten()
    
    true_vals = test_df['close'].values
    rmse = math.sqrt(mean_squared_error(true_vals, preds))
    mae = mean_absolute_error(true_vals, preds)
    mape = mean_absolute_percentage_error(true_vals, preds)
    
    return {"rmse": float(rmse), "mae": float(mae), "mape": float(mape)}, true_vals, preds

def train_one(csv_path):
    fname = os.path.basename(csv_path)
    symbol = fname.replace(".csv", "")
    print(f"\n=== Training for {symbol} ===")
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  Failed to read {fname}: {e}")
        return
    
    if 'date' not in df.columns or 'close' not in df.columns:
        print(f"  Skipping {fname} — required columns 'date' or 'close' missing")
        return
    
    df = df.sort_values('date').reset_index(drop=True)
    
    try:
        train_df, test_df, scaler, X_train, y_train = prepare_data(df, WINDOW, TEST_DAYS)
    except Exception as e:
        print(f"  Data prep failed for {symbol}: {e}")
        return
    
    if X_train.shape[0] == 0:
        print(f"  Not enough training data for {symbol}, skipping.")
        return
    
    model = build_model(WINDOW)
    callbacks = []
    if EARLY_STOPPING:
        callbacks.append(EarlyStopping(monitor='loss', patience=5, restore_best_weights=True))
    
    print(f"  Training samples: {X_train.shape[0]}, window={WINDOW}, epochs={EPOCHS}")
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=VERBOSE, callbacks=callbacks)
    
    # Evaluate
    metrics, true_vals, preds = eval_on_test(df, scaler, model, WINDOW, TEST_DAYS)
    print(f"  ✅ {symbol} metrics -> RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, MAPE: {metrics['mape']:.4f}")
    
    # Save artifacts
    sym_dir = os.path.join(OUT_FOLDER, symbol)
    os.makedirs(sym_dir, exist_ok=True)
    
    try:
        model_path = os.path.join(sym_dir, "model.h5")
        model.save(model_path)
    except Exception as e:
        print(f"  Error saving model for {symbol}: {e}")
    
    try:
        scaler_path = os.path.join(sym_dir, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
    except Exception as e:
        print(f"  Error saving scaler for {symbol}: {e}")
    
    meta = {
        "symbol": symbol,
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "window": WINDOW,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "test_days": TEST_DAYS,
        "metrics": metrics,
        "rows_in_data": int(len(df))
    }
    
    try:
        with open(os.path.join(sym_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    except Exception as e:
        print(f"  Error saving meta for {symbol}: {e}")
    
    print(f"  Saved artifacts to {sym_dir}")

def main():
    csv_files = [os.path.join(DATA_FOLDER, f) for f in os.listdir(DATA_FOLDER) if f.endswith('.csv')]
    
    if not csv_files:
        print("No CSV files found in DATA_FOLDER:", DATA_FOLDER)
        return
    
    for csv_path in sorted(csv_files):
        try:
            train_one(csv_path)
        except Exception as e:
            print(f"  Unexpected error training {csv_path}: {e}")

if __name__ == "__main__":
    main()
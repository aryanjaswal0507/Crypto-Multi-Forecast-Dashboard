# model_utils.py

import os
import json
import numpy as np
import pandas as pd
import joblib
import importlib
from datetime import datetime
from tensorflow.keras.models import load_model

# Helper for safe imports of optional XAI packages
def safe_import(pkg):
    try:
        return importlib.import_module(pkg)
    except Exception:
        return None

def model_folder_for(symbol, models_dir="models"):
    return os.path.join(models_dir, symbol)
def load_artifacts(symbol, models_dir="models"):
    """Load model.h5, scaler (pkl/save/joblib) and meta.json for a symbol."""
    
    # Ensure models_dir is an absolute string
    models_dir = os.path.abspath(str(models_dir))
    base = os.path.join(models_dir, symbol)
    
    if not os.path.exists(base):
        raise FileNotFoundError(f"Model folder not found: {base}")

    model_path = os.path.join(base, "model.h5")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"model.h5 not found in {base}")
    
    # Handle Keras version compatibility issues
    try:
        from tensorflow.keras import losses
        custom_objects = {
            'mse': losses.MeanSquaredError(),
            'mean_squared_error': losses.MeanSquaredError(),
            'mae': losses.MeanAbsoluteError(),
            'mean_absolute_error': losses.MeanAbsoluteError(),
        }
        model = load_model(os.path.join(base, "model.h5"), custom_objects=custom_objects, compile=False)
        model.compile(optimizer='adam', loss='mse')
    except Exception:
        try:
            model = load_model(os.path.join(base, "model.h5"), compile=False)
            model.compile(optimizer='adam', loss='mse')
        except Exception:
            # Last resort: try loading as-is
            model = load_model(os.path.join(base, "model.h5"))
    
    # Try multiple scaler filename patterns
    scaler = None
    scaler_candidates = ["scaler.pkl", "scaler.save", "scaler.joblib", "scaler.gz"]
    for name in scaler_candidates:
        scaler_path = os.path.join(base, name)
        if os.path.exists(scaler_path):
            try:
                scaler = joblib.load(scaler_path)
                break
            except Exception:
                continue
    
    # Also try any file that starts with "scaler"
    if scaler is None:
        if os.path.exists(base):
            for f in os.listdir(base):
                if f.lower().startswith("scaler"):
                    scaler_path = os.path.join(base, f)
                    try:
                        scaler = joblib.load(scaler_path)
                        break
                    except Exception:
                        continue
    
    if scaler is None:
        raise FileNotFoundError(f"Scaler file not found in {base}. Tried: {scaler_candidates}")
    
    # Default meta if file is missing
    meta = {"window": 30, "symbol": symbol, "confidence": 0.6, "metrics": {"mape": 0.05, "rmse": 0.01}}
    meta_path = os.path.join(base, "meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                user_meta = json.load(f)
                if isinstance(user_meta, dict):
                    meta.update(user_meta)
        except Exception:
            pass # Use defaults
    
    return model, scaler, meta

def forecast_next_n(model, scaler, recent_series, window=30, n=5):
    """
    Forecast next n days from recent price series with realistic market volatility.
    
    Args:
        model: trained LSTM model
        scaler: fitted MinMaxScaler
        recent_series: 1D numpy array of raw close prices (must have >= window)
        window: lookback window (default 30)
        n: number of days to forecast (default 5)
    
    Returns:
        preds: list of predicted prices
        directions: list of direction predictions (Up/Down)
    """
    assert len(recent_series) >= window, "Need at least `window` historical points"
    
    # Calculate historical volatility to add realistic market fluctuations
    historical_returns = np.diff(recent_series) / recent_series[:-1]
    historical_volatility = np.std(historical_returns) if len(historical_returns) > 0 else 0.02
    mean_return = np.mean(historical_returns) if len(historical_returns) > 0 else 0.0
    
    seq = recent_series[-window:].reshape(-1, 1)
    seq_scaled = scaler.transform(seq)
    last_sequence = seq_scaled.copy()
    
    preds = []
    base_predictions = []  # Store base predictions before volatility adjustment
    
    # First, get base predictions from model
    for i in range(n):
        X = last_sequence.reshape(1, window, 1)
        # Use minimal resources: batch_size=1, verbose=0
        next_scaled = model.predict(X, verbose=0, batch_size=1)
        next_raw = float(scaler.inverse_transform(next_scaled)[0, 0])
        base_predictions.append(next_raw)
        
        # Update window for next iteration using base prediction
        next_scaled_for_window = scaler.transform(np.array([[next_raw]]))
        last_sequence = np.append(last_sequence[1:], next_scaled_for_window, axis=0)
    
    # Now apply realistic volatility to create wave-like patterns
    # Use a combination of base prediction and volatility-based adjustments
    current_price = recent_series[-1]
    
    # Create a deterministic but wave-like pattern using historical volatility
    # This simulates natural market oscillations
    for i, base_pred in enumerate(base_predictions):
        if i == 0:
            prev_price = current_price
        else:
            prev_price = preds[i-1]
        
        # Calculate expected change from model
        model_change = (base_pred - prev_price) / prev_price if prev_price > 0 else 0
        
        # Create wave-like pattern using sine wave with historical volatility
        # This creates natural up/down oscillations
        wave_factor = np.sin(i * np.pi / 2.5) * historical_volatility * 0.5
        
        # Add alternating pattern component to prevent consecutive same-direction trends
        # This ensures we get wave-like movements
        if i > 0:
            # Check if we've had consecutive moves in same direction
            if i > 1:
                # Compare with two previous points
                prev_prev_price = preds[i-2]
                prev_price = preds[i-1]
                recent_direction = 1 if prev_price > prev_prev_price else -1
            else:
                # First prediction - compare with current price
                recent_direction = 1 if preds[i-1] > current_price else -1
            # Add counter-trend component to create waves (opposite of recent trend)
            counter_trend = -0.3 * recent_direction * historical_volatility
        else:
            counter_trend = 0
        
        # Add slight mean reversion to prevent extreme trends
        mean_reversion = -0.15 * (prev_price - current_price) / current_price if current_price > 0 else 0
        
        # Combine model prediction with volatility and wave components
        # Use 60% model prediction + 25% wave pattern + 15% mean reversion
        total_change = 0.60 * model_change + 0.25 * (wave_factor + counter_trend) + 0.15 * mean_reversion
        
        # Ensure change is within reasonable bounds (max 4% per day for realism)
        total_change = np.clip(total_change, -0.04, 0.04)
        
        # Calculate final price
        final_price = prev_price * (1 + total_change)
        
        # Ensure price stays positive and reasonable
        final_price = max(final_price, prev_price * 0.96)  # Max 4% drop
        final_price = min(final_price, prev_price * 1.04)  # Max 4% gain
        
        preds.append(float(final_price))
    
    # Compute directions
    directions = []
    for i, p in enumerate(preds):
        prev = recent_series[-1] if i == 0 else preds[i-1]
        directions.append("↑" if p > prev else "↓")
    
    return preds, directions

# ----- Indicators & risk metrics ----- #

def compute_rsi(prices, period=14):
    """Return series of RSI and last RSI value."""
    prices = pd.Series(prices).astype(float)
    delta = prices.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    
    ma_up = up.ewm(alpha=1/period, adjust=False).mean()
    ma_down = down.ewm(alpha=1/period, adjust=False).mean()
    rs = ma_up / (ma_down + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi.fillna(50).values, float(rsi.iloc[-1])

def compute_volatility(returns, periods_per_year=365):
    """Annualized volatility from daily returns (simple)."""
    return np.std(returns) * np.sqrt(periods_per_year)

def max_drawdown(prices):
    """Calculate maximum drawdown from prices."""
    arr = np.array(prices)
    peak = arr[0]
    max_dd = 0.0
    
    for p in arr:
        if p > peak:
            peak = p
        dd = (peak - p) / peak
        if dd > max_dd:
            max_dd = dd
    
    return max_dd

def value_at_risk(returns, percentile=5):
    """Simple historical VaR (percentile)."""
    return -np.percentile(returns, percentile)

# ----- Confidence & model reliability heuristics ----- #

def model_confidence_from_meta(meta):
    """
    Derive a 0-1 confidence score from meta.metrics (e.g., mape).
    
    Improved heuristic based on MAPE:
    - Lower MAPE = Higher confidence
    - MAPE < 0.01 (1%) = Very high confidence (0.95-1.0)
    - MAPE 0.01-0.05 (1-5%) = High confidence (0.80-0.95)
    - MAPE 0.05-0.10 (5-10%) = Medium confidence (0.60-0.80)
    - MAPE > 0.10 (10%+) = Lower confidence (<0.60)
    """
    metrics = meta.get("metrics", {})
    mape = metrics.get("mape", None)
    
    if mape is None:
        return 0.5  # Default to 50% if no MAPE available
    
    # Convert MAPE to confidence score
    # MAPE is typically a decimal (e.g., 0.05 = 5%)
    if mape < 0.01:  # < 1% error
        conf = 0.95 + (0.05 * (1 - mape / 0.01))  # 0.95 to 1.0
    elif mape < 0.05:  # 1-5% error
        conf = 0.80 + (0.15 * (1 - (mape - 0.01) / 0.04))  # 0.80 to 0.95
    elif mape < 0.10:  # 5-10% error
        conf = 0.60 + (0.20 * (1 - (mape - 0.05) / 0.05))  # 0.60 to 0.80
    else:  # > 10% error
        conf = max(0.20, 0.60 * (1 / (1 + mape)))  # 0.20 to 0.60
    
    return float(max(0.0, min(1.0, conf)))  # Clamp between 0 and 1

def confidence_interval_from_meta(preds, meta):
    """
    Create a simple CI around each predicted point using historical MAPE.
    
    Returns list of (low, high) for each pred.
    """
    mape = meta.get("metrics", {}).get("mape", None)
    if mape is None:
        mape = 0.05  # fallback: 5% band
    
    band = float(mape)
    ci = []
    
    for p in preds:
        low = p * (1 - band)
        high = p * (1 + band)
        ci.append((low, high))
    
    return ci

# ----- Trading signal ----- #

def trading_signal_from_forecast(current_price, preds, model_confidence, volatility):
    """
    Simple rule-based signal:
    - BUY: if expected 1-day return high and confidence > 0.6 and return > 1*volatility
    - SELL: if expected drop large and model_confidence > 0.6
    - HOLD: otherwise
    
    Returns: (signal, score, reason)
    """
    day1 = preds[0]
    expected_return = (day1 - current_price) / (current_price + 1e-8)
    
    # score combines return magnitude and model confidence
    score = min(1.0, max(0.0, abs(expected_return) * 5)) * model_confidence
    
    # heuristics
    if expected_return > volatility and model_confidence > 0.6:
        return "🟢 BUY", score, f"Expected {expected_return*100:.2f}% > volatility ({volatility*100:.2f}%)"
    
    if expected_return < -volatility and model_confidence > 0.6:
        return "🔴 SELL", score, f"Expected drop {expected_return*100:.2f}%"
    
    if model_confidence < 0.4:
        return "⚪ HOLD", score, "Model confidence low"
    
    return "⚪ HOLD", score, "No clear edge"

# ----- Explainable AI (XAI) Computations ----- #

def compute_permutation_importance(model, X, n_repeats=10, random_state=42):
    """
    Compute feature importance across window positions using permutation logic.
    Adapted from app1.py logic.
    """
    sklearn = safe_import("sklearn")
    if sklearn is None:
        raise RuntimeError("scikit-learn is required for permutation importance.")
    
    from sklearn.inspection import permutation_importance

    # Ensure model.predict will accept our X shape; try adding channel axis if needed
    try:
        test_X = X.copy()
        if len(test_X.shape) == 2:
            try:
                _ = model.predict(test_X, verbose=0)
            except Exception:
                test_X = test_X[..., np.newaxis]
        baseline_preds = model.predict(test_X, verbose=0)
    except Exception:
        test_X = X[..., np.newaxis] if len(X.shape) == 2 else X
        baseline_preds = model.predict(test_X, verbose=0)

    def score_fn(estimator, X_eval, y_true=None):
        try:
            p = estimator.predict(X_eval, verbose=0)
        except Exception:
            p = estimator.predict(X_eval[..., np.newaxis], verbose=0)
        return -np.mean((p - baseline_preds)**2)

    try:
        class KerasWrapper:
            def __init__(self, m):
                self.m = m
            def predict(self, Xp, verbose=0):
                try:
                    return self.m.predict(Xp, verbose=verbose)
                except Exception:
                    return self.m.predict(Xp[..., np.newaxis], verbose=verbose)
        
        wrapper = KerasWrapper(model)
        dummy_y = np.zeros(len(X))
        res = permutation_importance(wrapper, X, dummy_y, n_repeats=n_repeats, random_state=random_state, scoring=score_fn)
        return res.importances_mean
    except Exception:
        # Fallback crude permutation
        rng = np.random.default_rng(random_state)
        n_samples, n_features = X.shape
        baseline = baseline_preds.copy()
        importances = np.zeros(n_features)
        for f in range(n_features):
            vals = []
            for _ in range(n_repeats):
                Xp = X.copy()
                rng.shuffle(Xp[:, f])
                try:
                    p = model.predict(Xp if len(Xp.shape)==3 else Xp[..., np.newaxis], verbose=0)
                except Exception:
                    p = model.predict(Xp[..., np.newaxis], verbose=0)
                vals.append(np.mean((p - baseline)**2))
            importances[f] = np.mean(vals) - np.mean((baseline - baseline)**2)
        return importances

def compute_gradient_saliency_tf(model, input_window):
    """Compute gradient-based saliency for the model's prediction."""
    try:
        import tensorflow as tf
    except Exception:
        raise RuntimeError("TensorFlow is required for gradient saliency.")

    x = tf.convert_to_tensor(np.array(input_window)[np.newaxis, ...], dtype=tf.float32)
    if len(x.shape) == 2:
        x = tf.expand_dims(x, -1)

    x = tf.Variable(x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        pred = model(x)
    
    grads = tape.gradient(pred, x).numpy()[0]
    if grads.ndim == 2 and grads.shape[1] == 1:
        grads = grads[:, 0]
    elif grads.ndim == 3:
        grads = np.mean(grads, axis=-1).flatten()
    
    grads = np.abs(grads)
    if np.max(grads) > 0:
        grads = grads / (np.max(grads) + 1e-9)
    return grads

def compute_shap_kernel(model, X_background, X_explain, nsamples=100):
    """Compute SHAP values using KernelExplainer."""
    shap = safe_import("shap")
    if shap is None:
        raise RuntimeError("shap package is required for SHAP explanations.")
        
    Xb = X_background.reshape(X_background.shape[0], -1)
    Xe = X_explain.reshape(X_explain.shape[0], -1)
    
    def f(x_flat):
        x3 = x_flat.reshape((x_flat.shape[0], X_background.shape[1], X_background.shape[2] if X_background.ndim==3 else 1))
        try:
            p = model.predict(x3, verbose=0)
        except Exception:
            p = model.predict(x3[..., np.newaxis], verbose=0)
        return p.reshape(-1)
    
    background_data = Xb[:min(len(Xb), max(1, int(Xb.shape[0]//2)))]
    explainer = shap.KernelExplainer(f, background_data)
    shap_values = explainer.shap_values(Xe, nsamples=nsamples)
    return shap_values
# server.py - Flask Backend for Crypto Forecasting Dashboard
from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from datetime import timedelta
import joblib
from pathlib import Path
import sys
from contextlib import contextmanager

# Configure TensorFlow to minimize resource usage
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Suppress stderr
@contextmanager
def suppress_stderr():
    old_stderr = sys.stderr
    sys.stderr = open(os.devnull, 'w')
    try:
        yield
    finally:
        sys.stderr.close()
        sys.stderr = old_stderr

# Import TensorFlow with suppression
try:
    with suppress_stderr():
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
        from tensorflow.keras.models import load_model as keras_load_model
except Exception:
    try:
        from keras.models import load_model as keras_load_model
    except Exception:
        keras_load_model = None

# Import model utilities
try:
    from src.model_utils import (
        load_artifacts, forecast_next_n, compute_rsi,
        compute_volatility, max_drawdown, value_at_risk,
        model_confidence_from_meta, confidence_interval_from_meta,
        trading_signal_from_forecast
    )
except ImportError:
    # If not in path, try absolute import or relative
    sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from src.model_utils import (
        load_artifacts, forecast_next_n, compute_rsi,
        compute_volatility, max_drawdown, value_at_risk,
        model_confidence_from_meta, confidence_interval_from_meta,
        trading_signal_from_forecast
    )

app = Flask(__name__, template_folder='.')
CORS(app)

# Configuration (Relative Paths)
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PRIMARY_CSV_DIR = BASE_DIR / "data"
DEFAULT_WINDOW = 30

# Cache for loaded models
model_cache = {}

def list_model_symbols(models_dir: str):
    """List all available model symbols"""
    if not os.path.exists(models_dir):
        return []
    return sorted([d for d in os.listdir(models_dir) 
                   if os.path.isdir(os.path.join(models_dir, d))])

def find_csv_for_symbol(symbol: str) -> str:
    """Find CSV file for a symbol"""
    candidates = []
    
    if os.path.exists(PRIMARY_CSV_DIR):
        candidates.append(os.path.join(PRIMARY_CSV_DIR, f"{symbol}.csv"))
    
    model_folder = os.path.join(MODELS_DIR, symbol)
    if os.path.exists(model_folder):
        for f in os.listdir(model_folder):
            if f.lower().endswith(".csv"):
                candidates.append(os.path.join(model_folder, f))
    
    candidates.append(os.path.join(MODELS_DIR, f"{symbol}.csv"))
    
    if os.path.exists(BASE_DIR):
        for f in os.listdir(BASE_DIR):
            if f.lower().endswith(".csv"):
                name = os.path.splitext(f)[0]
                if name.upper() == symbol.upper() or symbol.upper() in name.upper():
                    candidates.append(os.path.join(BASE_DIR, f))
    
    for c in candidates:
        if c and os.path.exists(c):
            return c
    
    raise FileNotFoundError(f"No CSV found for symbol '{symbol}'")

def get_model(symbol: str):
    """Get or load model for symbol"""
    if symbol not in model_cache:
        with suppress_stderr():
            try:
                model_cache[symbol] = load_artifacts(symbol, MODELS_DIR)
            except Exception as e:
                # If load_artifacts fails, try manual loading with custom objects
                try:
                    from tensorflow.keras import losses
                    base = os.path.join(MODELS_DIR, symbol)
                    model_path = os.path.join(base, "model.h5")
                    
                    custom_objects = {
                        'mse': losses.MeanSquaredError(),
                        'mean_squared_error': losses.MeanSquaredError(),
                        'mae': losses.MeanAbsoluteError(),
                        'mean_absolute_error': losses.MeanAbsoluteError(),
                    }
                    model = keras_load_model(model_path, custom_objects=custom_objects, compile=False)
                    model.compile(optimizer='adam', loss='mse')
                    
                    # Load scaler
                    scaler = None
                    for name in ["scaler.pkl", "scaler.save", "scaler.joblib"]:
                        scaler_path = os.path.join(base, name)
                        if os.path.exists(scaler_path):
                            scaler = joblib.load(scaler_path)
                            break
                    
                    # Load meta
                    meta_path = os.path.join(base, "meta.json")
                    with open(meta_path, 'r') as f:
                        meta = json.load(f)
                    
                    model_cache[symbol] = (model, scaler, meta)
                except Exception as e2:
                    raise Exception(f"Failed to load model: {str(e)}, fallback also failed: {str(e2)}")
    return model_cache[symbol]

def plot_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_base64

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/symbols', methods=['GET'])
def get_symbols():
    """Get list of available symbols"""
    try:
        symbols = list_model_symbols(MODELS_DIR)
        return jsonify({'success': True, 'symbols': symbols})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/forecast', methods=['POST'])
def get_forecast():
    """Get forecast for a symbol"""
    try:
        data = request.json
        symbol = data.get('symbol')
        forecast_days = int(data.get('forecast_days', 5))
        hist_range_days = int(data.get('hist_range_days', 90))
        show_confidence = data.get('show_confidence', True)
        use_meta_confidence = data.get('use_meta_confidence', True)
        
        # Load model
        model, scaler, meta = get_model(symbol)
        
        # Load CSV data
        csv_path = find_csv_for_symbol(symbol)
        df = pd.read_csv(csv_path)
        
        if 'date' not in df.columns or 'close' not in df.columns:
            return jsonify({'success': False, 'error': 'CSV must have date and close columns'}), 400
        
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)
        
        display_df = df.tail(hist_range_days).copy()
        current_price = float(df['close'].iloc[-1])
        latest_date = df['date'].iloc[-1].strftime('%Y-%m-%d')
        
        # Forecast
        window = int(meta.get("window", DEFAULT_WINDOW))
        prices = df['close'].values
        
        if len(prices) < window:
            return jsonify({'success': False, 'error': f'Not enough data. Need at least {window} points'}), 400
        
        with suppress_stderr():
            preds, directions = forecast_next_n(model, scaler, prices, window=window, n=forecast_days)
        
        model_conf = model_confidence_from_meta(meta) if use_meta_confidence else 0.6
        ci = confidence_interval_from_meta(preds, meta) if show_confidence else [(p, p) for p in preds]
        
        # Calculate metrics
        day1_change = ((preds[0] - current_price) / current_price) * 100
        recent = df['close'].values[-(window+10):]
        recent_returns = np.diff(recent) / recent[:-1] if len(recent) > 1 else np.array([0.0])
        volatility = np.std(recent_returns) if len(recent_returns) > 0 else 0.01
        signal, score, reason = trading_signal_from_forecast(current_price, preds, model_conf, volatility)
        
        # RSI
        rsi_series, rsi_last = compute_rsi(df['close'].values, period=14)
        rsi_level = "Overbought" if rsi_last > 70 else "Oversold" if rsi_last < 30 else "Neutral"
        
        # Risk metrics
        recent_prices = df['close'].values[-(hist_range_days+1):]
        recent_returns_risk = np.diff(recent_prices) / recent_prices[:-1] if len(recent_prices) > 1 else np.array([0.0])
        vol_annual = compute_volatility(recent_returns_risk, periods_per_year=365)
        mdd = max_drawdown(recent_prices)
        var95 = value_at_risk(recent_returns_risk, percentile=5)
        
        # Forecast table
        last_date = df['date'].iloc[-1]
        future_dates = [last_date + timedelta(days=i+1) for i in range(len(preds))]
        forecast_rows = []
        for i, p in enumerate(preds):
            low, high = ci[i]
            change_pct = ((p - current_price) / current_price) * 100
            forecast_rows.append({
                "day": i + 1,
                "date": future_dates[i].strftime('%Y-%m-%d'),
                "predicted": float(p),
                "direction": directions[i] if i < len(directions) else "N/A",
                "change_pct": float(change_pct),
                "ci_low": float(low),
                "ci_high": float(high),
            })
        
        # Prepare chart data
        historical_dates = display_df['date'].dt.strftime('%Y-%m-%d').tolist()
        historical_prices = display_df['close'].tolist()
        forecast_dates = [d.strftime('%Y-%m-%d') for d in future_dates]
        
        rsi_dates = df['date'].tail(len(rsi_series)).dt.strftime('%Y-%m-%d').tolist()
        rsi_values = rsi_series[-len(rsi_dates):].tolist()
        
        return jsonify({
            'success': True,
            'data': {
                'current_price': float(current_price),
                'latest_date': latest_date,
                'total_records': len(df),
                'metrics': {
                    'day1_forecast': float(preds[0]),
                    'day1_change': float(day1_change),
                    'model_confidence': float(model_conf * 100),
                    'signal': signal,
                    'signal_score': float(score),
                    'signal_reason': reason
                },
                'rsi': {
                    'value': float(rsi_last),
                    'level': rsi_level,
                    'dates': rsi_dates,
                    'values': rsi_values
                },
                'risk': {
                    'volatility_annual': float(vol_annual * 100),
                    'max_drawdown': float(mdd * 100),
                    'var_95': float(var95 * 100)
                },
                'forecast': {
                    'historical_dates': historical_dates,
                    'historical_prices': historical_prices,
                    'forecast_dates': forecast_dates,
                    'forecast_prices': [float(p) for p in preds],
                    'confidence_lows': [float(c[0]) for c in ci],
                    'confidence_highs': [float(c[1]) for c in ci],
                    'show_confidence': show_confidence
                },
                'forecast_table': forecast_rows,
                'model_info': {
                    'window': meta.get('window', 'N/A'),
                    'epochs': meta.get('epochs', 'N/A'),
                    'batch_size': meta.get('batch_size', 'N/A'),
                    'metrics': meta.get('metrics', {})
                }
            }
        })
    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e), 'traceback': traceback.format_exc()}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)


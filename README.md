# 📈 Crypto Multi-Forecast Dashboard

A professional cryptocurrency price forecasting dashboard built with **Streamlit**, **Flask**, **TensorFlow (LSTM)**, and **Explainable AI (XAI)** integration. This project provides real-time predictive intelligence using deep learning and automated risk analysis.

Developed by **Aryan Jaswal**.

## 🚀 Features

- **Multi-Crypto Intelligence**: Supports 20+ cryptocurrency symbols with dynamic model loading.
- **LSTM Deep Learning**: Hybrid forecasting engine combining LSTM pattern recognition with statistical market oscillations.
- **Dynamic Horizon**: Adjustable forecasting from 1 to 14 days into the future.
- **Historical Analysis**: Flexible lookback ranges (7D to 1Y) to determine market "context" and volatility.
- **Technical Indicators**: Real-time RSI (14), Volatility, and Max Drawdown calculations.
- **Explainable AI (XAI)**:
  - **Permutation Importance**: Discover which time-steps influence the model most.
  - **Gradient Saliency**: Visualize local attention in the input window.
  - **SHAP (Kernel)**: Deep transparency through model-agnostic feature attribution.
- **Risk Metrics**: Integrated Value-at-Risk (VaR) and annual volatility for risk management.

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd <repo-name>
   ```

2. **Set up virtual environment**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 📈 Usage

### Launching the Dashboard (Streamlit)
The recommended way to use the dashboard is via Streamlit:
```bash
streamlit run app.py
```

### Running the API & Web Dashboard (Flask)
Alternatively, run the Flask backend to serve the custom HTML dashboard:
```bash
python server.py
```
*Access via: http://localhost:5001*

### Training Your Own Models
To train/retrain models for the CSV files in `data/`:
```bash
python prediction.py
```

## 📜 License
This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## ⚠️ Disclaimer
**Educational Use Only.** AI-generated forecasts are for informational purposes and do NOT constitute financial advice. Cryptocurrency markets are extremely volatile. **Trade at your own risk.**

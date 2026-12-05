# DemandCast: Multi-Horizon Demand Forecasting & Inventory Intelligence

DemandCast is an end-to-end AI/ML supply-chain analytics and inventory decision-intelligence web application built with Python, PyTorch, XGBoost Quantile Regressors, SHAP, Plotly, and Streamlit.

## Key Capabilities

1. **Synthetic Retail & FMCG Data Engine (`src/data_generator.py`)**
   - Generates 730 days (2 years) of daily demand across 3 retail stores and 5 FMCG SKUs (`10,950` rows).
   - Simulates annual seasonality, weekend footfall spikes, holiday surges, promotional campaigns, price elasticity, regional temperature sensitivity, supplier lead times, and daily stock trajectories.

2. **Multi-Horizon Time-Series Forecasting (`src/train_pipeline.py`)**
   - **Feature Engineering**: Lag features (`lag_7`, `lag_14`, `lag_28`), shifted rolling statistics (`rolling_mean_7`, `rolling_std_7`), and calendar cyclical features (`day_of_week`, `month`, `is_weekend`, plus sin/cos encodings).
   - **PyTorch LSTM (`DemandLSTM`)**: Direct multi-horizon neural network predicting up to 30 days ahead from 28-day historical windows.
   - **Quantile Gradient Boosting (P10 / P50 / P90)**: XGBoost quantile regressors outputting median forecasts alongside lower (`P10`) and upper (`P90`) demand uncertainty bounds.
   - **Evaluation Metrics**: Out-of-sample MAE, RMSE, MAPE, and Weighted Quantile Loss (WQL).

3. **Inventory Intelligence & Reorder Engine (`src/inventory_optimizer.py`)**
   - Computes **Safety Stock**, **Reorder Point (ROP)**, **Economic Order Quantity (EOQ)**, **Days of Supply**, and **Potential Lost Sales Prevented ($)**.
   - Classifies every Store-SKU into `Critical Stockout Risk`, `Low Stock - Reorder Soon`, `Optimal`, or `Overstock`.

4. **Explainable AI (`src/explainability.py`)**
   - Integrates `shap.TreeExplainer` to quantify how promotions, holidays, price changes, recent sales momentum, and seasonality drive demand up or down.

5. **Interactive Streamlit Dashboard (`app.py`)**
   - **Executive Supply Chain Overview**: Network KPIs, category-level trends, and replenishment watchlist.
   - **Multi-Horizon Demand Forecaster**: Interactive 7/14/30-day forecasts with P10–P90 uncertainty bands, LSTM overlay, and real-time SHAP driver attribution.
   - **Inventory Intelligence & What-If Simulator**: Live sliders for Promotion Discount %, Supplier Lead Time Days, and Safety Service Level (90%–99%) with CSV Purchase Order export.
   - **Model Benchmarks & Accuracy**: Side-by-side LSTM vs. Quantile GBDT metrics, parity plots, and residual error diagnostics.

## Project Structure

```text
DemandCast/
├── app.py                     # Interactive Streamlit dashboard
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── data/
│   └── retail_demand.csv      # Generated 730-day retail dataset (10,950 rows)
├── models/
│   ├── lstm_model.pt          # Trained PyTorch DemandLSTM weights
│   ├── lstm_scalers.joblib    # Sequence & target StandardScalers
│   ├── quantile_models.joblib # Trained P10, P50, P90 XGBoost models
│   ├── encoders.joblib        # Categorical LabelEncoders
│   ├── metrics.json           # Holdout evaluation metrics
│   └── test_predictions.csv   # Out-of-sample predictions & residuals
└── src/
    ├── __init__.py
    ├── data_generator.py      # Synthetic FMCG demand generator
    ├── train_pipeline.py      # Feature engineering, training & inference
    ├── inventory_optimizer.py # Safety Stock, ROP, EOQ & risk engine
    └── explainability.py      # SHAP driver attribution
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.data_generator
python -m src.train_pipeline
streamlit run app.py
```

> Note: On first launch, `app.py` also automatically generates the dataset and trains the models if any artifacts are missing.

"""
Multi-Horizon Time-Series Forecasting Pipeline for DemandCast.

Implements:
1. Feature engineering: lag_7, lag_14, lag_28, rolling_mean_7, rolling_std_7,
   and calendar cyclical features (day_of_week, month, is_weekend + sin/cos encodings).
2. PyTorch LSTM neural network for direct multi-horizon forecasting (up to 30 days).
3. Quantile Gradient Boosting (XGBoost P10 / P50 / P90 regressors) as a
   fast, tabular Temporal Fusion / Quantile forecasting engine with prediction intervals.
4. Evaluation on a chronological holdout set (MAE, RMSE, MAPE, Weighted Quantile Loss)
   and serialization of models, scalers, encoders, metrics, and test diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

from src.data_generator import DEFAULT_DATA_PATH, RETAIL_HOLIDAYS, generate_synthetic_data

# OS-agnostic project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

SEQ_LEN = 28
MAX_HORIZON = 30
TEST_DAYS = 60

# Ordered feature list used by both the Quantile GBDT models and SHAP explainability
TABULAR_FEATURES = [
    "Store_Encoded",
    "SKU_Encoded",
    "Category_Encoded",
    "Unit_Price",
    "Is_Promo",
    "Is_Holiday",
    "Temperature",
    "Lead_Time_Days",
    "day_of_week",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_std_7",
]

# Sequence features fed into the PyTorch LSTM at each historical timestep
LSTM_SEQ_FEATURES = [
    "Units_Sold",
    "Unit_Price",
    "Is_Promo",
    "Is_Holiday",
    "Temperature",
    "day_of_week",
    "month",
    "is_weekend",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "lag_7",
    "rolling_mean_7",
    "Store_Encoded",
    "SKU_Encoded",
]


class DemandLSTM(nn.Module):
    """Two-layer PyTorch LSTM outputting a 30-day multi-horizon demand vector."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = MAX_HORIZON,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Take the final hidden representation of the sequence window
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        return self.head(last_hidden)


def engineer_features(
    df: pd.DataFrame,
    encoders: dict[str, LabelEncoder] | None = None,
    fit_encoders: bool = False,
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Create lag, rolling, and cyclical calendar features grouped by Store_ID and SKU_ID.

    Parameters
    ----------
    df : pd.DataFrame
        Raw demand dataframe containing Date, Store_ID, SKU_ID, Units_Sold, etc.
    encoders : dict[str, LabelEncoder] | None
        Existing label encoders for categorical columns.
    fit_encoders : bool
        If True, fit new LabelEncoders on the dataframe.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, LabelEncoder]]
        Feature-engineered dataframe and fitted encoders dictionary.
    """
    feat_df = df.copy()
    feat_df["Date"] = pd.to_datetime(feat_df["Date"])
    feat_df = feat_df.sort_values(["Store_ID", "SKU_ID", "Date"]).reset_index(drop=True)

    # Encode categorical IDs cleanly
    if encoders is None or fit_encoders:
        encoders = {
            "Store_ID": LabelEncoder().fit(feat_df["Store_ID"]),
            "SKU_ID": LabelEncoder().fit(feat_df["SKU_ID"]),
            "Category": LabelEncoder().fit(feat_df["Category"]),
        }

    feat_df["Store_Encoded"] = encoders["Store_ID"].transform(feat_df["Store_ID"])
    feat_df["SKU_Encoded"] = encoders["SKU_ID"].transform(feat_df["SKU_ID"])
    feat_df["Category_Encoded"] = encoders["Category"].transform(feat_df["Category"])

    # Calendar & cyclical features
    feat_df["day_of_week"] = feat_df["Date"].dt.day_of_week
    feat_df["month"] = feat_df["Date"].dt.month
    feat_df["is_weekend"] = (feat_df["day_of_week"] >= 5).astype(int)
    feat_df["dow_sin"] = np.sin(2.0 * np.pi * feat_df["day_of_week"] / 7.0)
    feat_df["dow_cos"] = np.cos(2.0 * np.pi * feat_df["day_of_week"] / 7.0)
    feat_df["month_sin"] = np.sin(2.0 * np.pi * feat_df["month"] / 12.0)
    feat_df["month_cos"] = np.cos(2.0 * np.pi * feat_df["month"] / 12.0)

    # Group-wise lag features and shifted rolling statistics (shift(1) prevents leakage)
    grouped = feat_df.groupby(["Store_ID", "SKU_ID"])["Units_Sold"]
    feat_df["lag_7"] = grouped.shift(7)
    feat_df["lag_14"] = grouped.shift(14)
    feat_df["lag_28"] = grouped.shift(28)

    shifted_sales = grouped.shift(1)
    feat_df["rolling_mean_7"] = (
        shifted_sales.groupby([feat_df["Store_ID"], feat_df["SKU_ID"]])
        .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
    )
    feat_df["rolling_std_7"] = (
        shifted_sales.groupby([feat_df["Store_ID"], feat_df["SKU_ID"]])
        .transform(lambda s: s.rolling(window=7, min_periods=1).std())
        .fillna(0.0)
    )

    return feat_df, encoders


def compute_metrics(
    y_true: np.ndarray,
    y_pred_p50: np.ndarray,
    y_pred_p10: np.ndarray | None = None,
    y_pred_p90: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), and Weighted Quantile Loss (WQL)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred_p50 = np.asarray(y_pred_p50, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred_p50))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred_p50)))
    denom = np.maximum(np.abs(y_true), 1.0)
    mape = float(np.mean(np.abs(y_true - y_pred_p50) / denom) * 100.0)

    # Pinball / Quantile loss helper
    def pinball_loss(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
        err = y - q_pred
        return float(np.sum(np.maximum(q * err, (q - 1.0) * err)))

    total_actual = float(np.sum(np.abs(y_true))) + 1e-8
    if y_pred_p10 is not None and y_pred_p90 is not None:
        ql_10 = 2.0 * pinball_loss(y_true, y_pred_p10, 0.10) / total_actual
        ql_50 = 2.0 * pinball_loss(y_true, y_pred_p50, 0.50) / total_actual
        ql_90 = 2.0 * pinball_loss(y_true, y_pred_p90, 0.90) / total_actual
        wql = float((ql_10 + ql_50 + ql_90) / 3.0)
    else:
        wql = float(2.0 * pinball_loss(y_true, y_pred_p50, 0.50) / total_actual)

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MAPE": round(mape, 2),
        "WQL": round(wql, 4),
    }


def _build_lstm_sequences(
    df: pd.DataFrame,
    seq_scaler: StandardScaler,
    target_scaler: StandardScaler,
    cutoff_date: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding (SEQ_LEN -> MAX_HORIZON) windows split cleanly by cutoff_date.
    Training windows end strictly before or at cutoff_date - MAX_HORIZON so targets
    never cross into the test period.
    """
    X_train, y_train, X_test, y_test = [], [], [], []
    test_start = cutoff_date + pd.Timedelta(days=1)

    for (_, _), group in df.groupby(["Store_ID", "SKU_ID"]):
        g = group.sort_values("Date").reset_index(drop=True)
        feat_scaled = seq_scaler.transform(g[LSTM_SEQ_FEATURES].to_numpy(dtype=np.float32))
        targets_scaled = target_scaler.transform(
            g[["Units_Sold"]].to_numpy(dtype=np.float32)
        ).ravel()
        dates = g["Date"].to_numpy()

        n = len(g)
        for i in range(SEQ_LEN, n - MAX_HORIZON + 1):
            window_x = feat_scaled[i - SEQ_LEN : i]
            window_y = targets_scaled[i : i + MAX_HORIZON]
            first_target_date = pd.Timestamp(dates[i])
            last_target_date = pd.Timestamp(dates[i + MAX_HORIZON - 1])

            if last_target_date <= cutoff_date:
                X_train.append(window_x)
                y_train.append(window_y)
            elif first_target_date >= test_start:
                X_test.append(window_x)
                y_test.append(window_y)

    return (
        np.asarray(X_train, dtype=np.float32),
        np.asarray(y_train, dtype=np.float32),
        np.asarray(X_test, dtype=np.float32),
        np.asarray(y_test, dtype=np.float32),
    )


def _train_lstm_model(
    feat_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 2e-3,
) -> tuple[DemandLSTM, StandardScaler, StandardScaler, np.ndarray, np.ndarray]:
    """Train the PyTorch multi-horizon DemandLSTM and return holdout predictions."""
    torch.manual_seed(42)
    np.random.seed(42)

    train_slice = feat_df[feat_df["Date"] <= cutoff_date]
    seq_scaler = StandardScaler().fit(train_slice[LSTM_SEQ_FEATURES].to_numpy(dtype=np.float32))
    target_scaler = StandardScaler().fit(train_slice[["Units_Sold"]].to_numpy(dtype=np.float32))

    X_train, y_train, X_test, y_test = _build_lstm_sequences(
        feat_df, seq_scaler, target_scaler, cutoff_date
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DemandLSTM(input_size=len(LSTM_SEQ_FEATURES), horizon=MAX_HORIZON).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.HuberLoss(delta=1.0)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        test_preds_scaled = model(torch.from_numpy(X_test).to(device)).cpu().numpy()

    # Evaluate using the 1-step ahead horizon (index 0) and full 30-day average accuracy
    y_test_inv = target_scaler.inverse_transform(y_test.reshape(-1, 1)).reshape(y_test.shape)
    preds_inv = target_scaler.inverse_transform(test_preds_scaled.reshape(-1, 1)).reshape(
        test_preds_scaled.shape
    )
    preds_inv = np.maximum(0.0, preds_inv)

    return model.cpu(), seq_scaler, target_scaler, y_test_inv, preds_inv


def _train_quantile_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[dict[str, XGBRegressor], pd.DataFrame]:
    """Train XGBoost quantile regressors for P10, P50, and P90 demand bounds."""
    X_train = train_df[TABULAR_FEATURES]
    y_train = train_df["Units_Sold"]
    X_test = test_df[TABULAR_FEATURES]

    quantiles = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
    models: dict[str, XGBRegressor] = {}
    preds: dict[str, np.ndarray] = {}

    for name, alpha in quantiles.items():
        reg = XGBRegressor(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            random_state=42,
            n_jobs=-1,
        )
        reg.fit(X_train, y_train)
        models[name] = reg
        preds[name] = np.maximum(0.0, reg.predict(X_test))

    # Guarantee monotonic quantile ordering: P10 <= P50 <= P90
    p10 = np.minimum(preds["p10"], preds["p50"])
    p90 = np.maximum(preds["p90"], preds["p50"])
    p50 = preds["p50"]

    eval_df = test_df[["Date", "Store_ID", "SKU_ID", "Category", "Units_Sold"]].copy()
    eval_df["Quantile_P10"] = np.round(p10, 2)
    eval_df["Quantile_P50"] = np.round(p50, 2)
    eval_df["Quantile_P90"] = np.round(p90, 2)
    return models, eval_df


def run_training_pipeline(
    data_path: Path | str | None = None,
    models_dir: Path | str | None = None,
) -> dict[str, Any]:
    """
    Execute the complete data loading, feature engineering, training, evaluation,
    and artifact saving pipeline.
    """
    csv_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raw_df = generate_synthetic_data(output_path=csv_path)
    else:
        raw_df = pd.read_csv(csv_path)

    feat_df, encoders = engineer_features(raw_df, fit_encoders=True)
    # Drop initial rows where lag_28 is NaN so both models train on complete lags
    clean_df = feat_df.dropna(subset=["lag_7", "lag_14", "lag_28"]).reset_index(drop=True)

    max_date = clean_df["Date"].max()
    cutoff_date = max_date - pd.Timedelta(days=TEST_DAYS)

    train_df = clean_df[clean_df["Date"] <= cutoff_date].reset_index(drop=True)
    test_df = clean_df[clean_df["Date"] > cutoff_date].reset_index(drop=True)

    # 1. Train Quantile Gradient Boosting (P10 / P50 / P90)
    quantile_models, eval_df = _train_quantile_models(train_df, test_df)
    quantile_metrics = compute_metrics(
        eval_df["Units_Sold"].to_numpy(),
        eval_df["Quantile_P50"].to_numpy(),
        eval_df["Quantile_P10"].to_numpy(),
        eval_df["Quantile_P90"].to_numpy(),
    )

    # 2. Train PyTorch Multi-Horizon LSTM
    lstm_model, seq_scaler, target_scaler, y_test_seq, preds_seq = _train_lstm_model(
        clean_df, cutoff_date=cutoff_date
    )
    # Evaluate LSTM across all multi-horizon test windows
    lstm_metrics = compute_metrics(y_test_seq.ravel(), preds_seq.ravel())

    # Align LSTM 1-step-ahead predictions on the test window for side-by-side residual diagnostics
    lstm_step1_rows = []
    device = torch.device("cpu")
    lstm_model.eval()
    for (store_id, sku_id), group in clean_df.groupby(["Store_ID", "SKU_ID"]):
        g = group.sort_values("Date").reset_index(drop=True)
        feat_scaled = seq_scaler.transform(g[LSTM_SEQ_FEATURES].to_numpy(dtype=np.float32))
        dates = g["Date"].to_numpy()
        for i in range(SEQ_LEN, len(g)):
            d = pd.Timestamp(dates[i])
            if d > cutoff_date:
                window_x = torch.from_numpy(feat_scaled[i - SEQ_LEN : i]).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred_scaled = lstm_model(window_x).numpy()[0, 0]
                pred_val = float(
                    max(0.0, target_scaler.inverse_transform([[pred_scaled]])[0, 0])
                )
                lstm_step1_rows.append(
                    {
                        "Date": d,
                        "Store_ID": store_id,
                        "SKU_ID": sku_id,
                        "LSTM_Pred": round(pred_val, 2),
                    }
                )

    lstm_eval_df = pd.DataFrame(lstm_step1_rows)
    merged_eval = eval_df.merge(lstm_eval_df, on=["Date", "Store_ID", "SKU_ID"], how="left")
    merged_eval["LSTM_Residual"] = merged_eval["Units_Sold"] - merged_eval["LSTM_Pred"]
    merged_eval["Quantile_Residual"] = merged_eval["Units_Sold"] - merged_eval["Quantile_P50"]

    # Update LSTM step-1 metrics on exact same test rows as well, plus store multi-horizon metrics
    lstm_step1_metrics = compute_metrics(
        merged_eval["Units_Sold"].to_numpy(),
        merged_eval["LSTM_Pred"].to_numpy(),
    )

    metrics_payload = {
        "Quantile_TFT": quantile_metrics,
        "LSTM_MultiHorizon": lstm_metrics,
        "LSTM_NextDay": lstm_step1_metrics,
        "training_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
    }

    # Persist all artifacts cleanly using joblib, PyTorch state_dict, JSON, and CSV
    joblib.dump(quantile_models, out_dir / "quantile_models.joblib")
    joblib.dump(encoders, out_dir / "encoders.joblib")
    joblib.dump(
        {
            "seq_scaler": seq_scaler,
            "target_scaler": target_scaler,
            "seq_features": LSTM_SEQ_FEATURES,
            "tabular_features": TABULAR_FEATURES,
            "seq_len": SEQ_LEN,
            "max_horizon": MAX_HORIZON,
        },
        out_dir / "lstm_scalers.joblib",
    )
    torch.save(lstm_model.state_dict(), out_dir / "lstm_model.pt")
    merged_eval.to_csv(out_dir / "test_predictions.csv", index=False)

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


def models_exist(models_dir: Path | str | None = None) -> bool:
    """Return True if all required trained model artifacts are present on disk."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    required = [
        "quantile_models.joblib",
        "encoders.joblib",
        "lstm_scalers.joblib",
        "lstm_model.pt",
        "metrics.json",
        "test_predictions.csv",
    ]
    return all((out_dir / fname).exists() for fname in required)


def load_artifacts(models_dir: Path | str | None = None) -> dict[str, Any]:
    """Load trained Quantile GBDT models, PyTorch LSTM, scalers, encoders, and metrics."""
    out_dir = Path(models_dir) if models_dir is not None else MODELS_DIR
    quantile_models = joblib.load(out_dir / "quantile_models.joblib")
    encoders = joblib.load(out_dir / "encoders.joblib")
    scalers_meta = joblib.load(out_dir / "lstm_scalers.joblib")

    lstm_model = DemandLSTM(
        input_size=len(scalers_meta["seq_features"]),
        horizon=scalers_meta["max_horizon"],
    )
    lstm_model.load_state_dict(
        torch.load(out_dir / "lstm_model.pt", map_location=torch.device("cpu"), weights_only=True)
    )
    lstm_model.eval()

    with open(out_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    test_predictions = pd.read_csv(out_dir / "test_predictions.csv")
    test_predictions["Date"] = pd.to_datetime(test_predictions["Date"])

    return {
        "quantile_models": quantile_models,
        "encoders": encoders,
        "lstm_model": lstm_model,
        "seq_scaler": scalers_meta["seq_scaler"],
        "target_scaler": scalers_meta["target_scaler"],
        "metrics": metrics,
        "test_predictions": test_predictions,
    }


def forecast_multi_horizon(
    raw_df: pd.DataFrame,
    artifacts: dict[str, Any],
    store_id: str,
    sku_id: str,
    horizon_days: int = 14,
    promo_discount_pct: float = 0.0,
    future_promo_active: bool | None = None,
    precomputed_feat_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate multi-horizon forecasts (P10, P50, P90 + LSTM) for a single Store & SKU.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (forecast_df with future dates and predictions, feature_matrix used for SHAP).
    """
    if precomputed_feat_df is not None:
        feat_df = precomputed_feat_df
    else:
        feat_df, _ = engineer_features(raw_df, encoders=artifacts["encoders"], fit_encoders=False)
    sub = (
        feat_df[(feat_df["Store_ID"] == store_id) & (feat_df["SKU_ID"] == sku_id)]
        .sort_values("Date")
        .reset_index(drop=True)
    )

    last_row = sub.iloc[-1]
    last_date = pd.Timestamp(last_row["Date"])

    # 1. Direct multi-horizon prediction from PyTorch LSTM using last SEQ_LEN days
    seq_window = sub.tail(SEQ_LEN)[LSTM_SEQ_FEATURES].to_numpy(dtype=np.float32)
    seq_scaled = artifacts["seq_scaler"].transform(seq_window)
    with torch.no_grad():
        lstm_tensor = torch.from_numpy(seq_scaled).unsqueeze(0)
        lstm_scaled_out = artifacts["lstm_model"](lstm_tensor).numpy()[0]
    lstm_full_30 = np.maximum(
        1.0,
        artifacts["target_scaler"].inverse_transform(lstm_scaled_out.reshape(-1, 1)).ravel(),
    )
    lstm_horizon = lstm_full_30[:horizon_days]

    # 2. Recursive multi-step forecast from Quantile XGBoost (P10, P50, P90)
    sales_history = list(sub["Units_Sold"].tail(35).astype(float).to_numpy())
    recent_temps = sub["Temperature"].tail(14).to_numpy()
    base_temp = float(np.mean(recent_temps))

    # Estimate non-promo base unit price for clean discount simulation
    non_promo_prices = sub.loc[sub["Is_Promo"] == 0, "Unit_Price"]
    ref_price = float(non_promo_prices.tail(30).mean()) if len(non_promo_prices) > 0 else float(last_row["Unit_Price"])

    if future_promo_active is None:
        future_promo_active = promo_discount_pct > 0.0

    q_models = artifacts["quantile_models"]
    forecast_rows: list[dict] = []
    shap_feature_rows: list[dict] = []

    for step in range(1, horizon_days + 1):
        f_date = last_date + pd.Timedelta(days=step)
        dow = int(f_date.day_of_week)
        month = int(f_date.month)
        is_wknd = int(dow >= 5)
        is_hol = int((f_date.month, f_date.day) in RETAIL_HOLIDAYS)

        # Simulate promotional schedule or user-specified discount scenario
        is_promo = 1 if (future_promo_active or is_hol == 1) else 0
        discount_factor = 1.0 - (promo_discount_pct / 100.0) if promo_discount_pct > 0 else (0.85 if is_promo else 1.0)
        unit_price = round(ref_price * discount_factor, 2)

        # Smooth seasonal temperature progression
        temp_est = round(base_temp + 0.8 * np.sin(2.0 * np.pi * f_date.day_of_year / 365.0), 1)

        lag_7 = sales_history[-7]
        lag_14 = sales_history[-14]
        lag_28 = sales_history[-28]
        rolling_mean_7 = float(np.mean(sales_history[-7:]))
        rolling_std_7 = float(np.std(sales_history[-7:], ddof=1))

        row_dict = {
            "Store_Encoded": int(last_row["Store_Encoded"]),
            "SKU_Encoded": int(last_row["SKU_Encoded"]),
            "Category_Encoded": int(last_row["Category_Encoded"]),
            "Unit_Price": unit_price,
            "Is_Promo": is_promo,
            "Is_Holiday": is_hol,
            "Temperature": temp_est,
            "Lead_Time_Days": int(last_row["Lead_Time_Days"]),
            "day_of_week": dow,
            "month": month,
            "is_weekend": is_wknd,
            "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
            "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
            "month_sin": float(np.sin(2.0 * np.pi * month / 12.0)),
            "month_cos": float(np.cos(2.0 * np.pi * month / 12.0)),
            "lag_7": float(lag_7),
            "lag_14": float(lag_14),
            "lag_28": float(lag_28),
            "rolling_mean_7": rolling_mean_7,
            "rolling_std_7": rolling_std_7,
        }
        shap_feature_rows.append(row_dict)
        X_step = np.array([[row_dict[col] for col in TABULAR_FEATURES]], dtype=np.float32)

        p10_raw = float(q_models["p10"].predict(X_step)[0])
        p50_raw = float(q_models["p50"].predict(X_step)[0])
        p90_raw = float(q_models["p90"].predict(X_step)[0])

        # Horizon uncertainty grows gently with sqrt(step) beyond day 1
        p50 = max(1.0, p50_raw)
        spread_scale = 1.0 + 0.025 * np.sqrt(step - 1)
        lower_half = max(2.0, p50 - min(p10_raw, p50)) * spread_scale
        upper_half = max(2.0, max(p90_raw, p50) - p50) * spread_scale
        p10 = max(1.0, p50 - lower_half)
        p90 = max(p50 + 1.0, p50 + upper_half)

        sales_history.append(p50)

        forecast_rows.append(
            {
                "Date": f_date,
                "Store_ID": store_id,
                "SKU_ID": sku_id,
                "Category": str(last_row["Category"]),
                "Unit_Price": unit_price,
                "Forecast_P10": round(p10, 2),
                "Forecast_P50": round(p50, 2),
                "Forecast_P90": round(p90, 2),
                "Forecast_LSTM": round(float(lstm_horizon[step - 1]), 2),
            }
        )

    return pd.DataFrame(forecast_rows), pd.DataFrame(shap_feature_rows)[TABULAR_FEATURES]


def forecast_all_skus(
    raw_df: pd.DataFrame,
    artifacts: dict[str, Any],
    horizon_days: int = 14,
    promo_discount_pct: float = 0.0,
) -> pd.DataFrame:
    """Generate multi-horizon forecasts across all Store_ID x SKU_ID combinations."""
    feat_df, _ = engineer_features(raw_df, encoders=artifacts["encoders"], fit_encoders=False)
    frames = []
    pairs = raw_df[["Store_ID", "SKU_ID"]].drop_duplicates().sort_values(["Store_ID", "SKU_ID"])
    for _, pair in pairs.iterrows():
        fc_df, _ = forecast_multi_horizon(
            raw_df=raw_df,
            artifacts=artifacts,
            store_id=pair["Store_ID"],
            sku_id=pair["SKU_ID"],
            horizon_days=horizon_days,
            promo_discount_pct=promo_discount_pct,
            precomputed_feat_df=feat_df,
        )
        frames.append(fc_df)
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    results = run_training_pipeline()
    print("Training pipeline completed successfully!")
    print(json.dumps(results, indent=2))

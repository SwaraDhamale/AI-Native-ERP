"""Model evaluation and project output validation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

EXPECTED_MODEL_FEATURES = [
    "lag_1",
    "lag_7",
    "lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
    "day_of_week",
    "month",
]


def calculate_mae_wape(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> tuple[float, float]:
    """Compute Mean Absolute Error (MAE) and Weighted Absolute Percentage Error (WAPE %)."""
    actual_arr = np.asarray(actual, dtype=float)
    pred_arr = np.asarray(predicted, dtype=float)
    mae = float(mean_absolute_error(actual_arr, pred_arr))
    denom = float(np.abs(actual_arr).sum())
    wape = float((np.abs(actual_arr - pred_arr).sum() / denom) * 100) if denom > 0 else 0.0
    return round(mae, 2), round(wape, 2)


def validate_project_outputs(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Validate required CSV artifacts, anomaly counts, and saved ML model."""
    required_csvs = [
        "cleaned_online_retail.csv",
        "combined_anomaly_report.csv",
        "invoice_anomalies.csv",
        "anomaly_reason_summary.csv",
        "anomaly_records.csv",
        "daily_product_demand.csv",
        "product_85123A_daily.csv",
        "model_comparison.csv",
        "next_7_days_forecast.csv",
    ]
    missing_files = [name for name in required_csvs if not (processed_dir / name).exists()]
    model_path = models_dir / "demand_forecasting_model.pkl"
    if not model_path.exists():
        missing_files.append("demand_forecasting_model.pkl")

    if missing_files:
        raise FileNotFoundError(f"Missing required project outputs: {missing_files}")

    cleaned_df = pd.read_csv(
        processed_dir / "cleaned_online_retail.csv",
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        low_memory=False,
    )
    combined_df = pd.read_csv(
        processed_dir / "combined_anomaly_report.csv",
        dtype={"InvoiceNo": "string", "StockCode": "string"},
        low_memory=False,
    )
    invoice_df = pd.read_csv(
        processed_dir / "invoice_anomalies.csv",
        dtype={"InvoiceNo": "string"},
    )
    model = joblib.load(model_path)
    model_features = list(getattr(model, "feature_names_in_", []))

    return {
        "cleaned_rows": len(cleaned_df),
        "combined_rows": len(combined_df),
        "unique_invoices_cleaned": int(cleaned_df["InvoiceNo"].nunique()),
        "unique_products_cleaned": int(cleaned_df["StockCode"].nunique()),
        "total_revenue": round(float(cleaned_df["Revenue"].sum()), 2),
        "total_units": int(cleaned_df["Quantity"].sum()),
        "unique_flagged_invoices_combined": int(
            combined_df.loc[combined_df["Is_Invoice_Anomaly"] == True, "InvoiceNo"].nunique()  # noqa: E712
        ),
        "invoice_anomalies_rows": len(invoice_df),
        "global_quantity_alerts": int(combined_df["Quantity_Anomaly"].sum()),
        "global_revenue_alerts": int(combined_df["Revenue_Anomaly"].sum()),
        "global_combined_alerts": int(combined_df["Is_Anomaly"].sum()),
        "product_quantity_alerts": int(combined_df["Product_Quantity_Anomaly"].sum()),
        "missing_anomaly_reasons": int(combined_df["Anomaly_Reasons"].isna().sum()),
        "model_type": type(model).__name__,
        "model_features_match": model_features == EXPECTED_MODEL_FEATURES,
    }

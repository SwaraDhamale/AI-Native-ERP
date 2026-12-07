"""Demand forecasting model loading, feature engineering, and recursive inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluation import (
    DATA_PROCESSED_DIR,
    EXPECTED_MODEL_FEATURES,
    MODELS_DIR,
    calculate_mae_wape,
)


def load_forecasting_model(models_dir: Path = MODELS_DIR) -> Any:
    """Load the persisted Random Forest demand forecasting model."""
    return joblib.load(models_dir / "demand_forecasting_model.pkl")


def load_model_comparison(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load model benchmark comparison table."""
    return pd.read_csv(processed_dir / "model_comparison.csv")


def load_saved_next_7_days(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load the pre-generated 7-day forecast CSV."""
    df = pd.read_csv(processed_dir / "next_7_days_forecast.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_daily_product_demand(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load aggregated daily product demand table."""
    df = pd.read_csv(
        processed_dir / "daily_product_demand.csv",
        dtype={"Product_ID": "string"},
    )
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def get_product_daily_series(
    daily_demand_df: pd.DataFrame | None = None,
    stock_code: str = "85123A",
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> pd.Series:
    """Return a continuous daily calendar series (fill_value=0) for a given StockCode."""
    if stock_code == "85123A" and (processed_dir / "product_85123A_daily.csv").exists():
        df_85123a = pd.read_csv(processed_dir / "product_85123A_daily.csv")
        df_85123a["Date"] = pd.to_datetime(df_85123a["Date"])
        series = df_85123a.set_index("Date")["Demand"].sort_index()
        series.index.name = "Date"
        return series

    if daily_demand_df is None:
        daily_demand_df = load_daily_product_demand(processed_dir)

    prod_df = daily_demand_df[daily_demand_df["Product_ID"] == stock_code]
    if prod_df.empty:
        raise ValueError(f"No daily demand records found for StockCode '{stock_code}'.")

    daily_sales = prod_df.groupby("Date")["Daily_Demand"].sum().sort_index()
    date_range = pd.date_range(start=daily_sales.index.min(), end=daily_sales.index.max(), freq="D")
    daily_sales = daily_sales.reindex(date_range, fill_value=0)
    daily_sales.index.name = "Date"
    return daily_sales


def get_top_forecastable_products(
    cleaned_df: pd.DataFrame,
    top_n: int = 20,
) -> pd.DataFrame:
    """Return products with the highest number of distinct selling days (excluding service lines)."""
    activity = (
        cleaned_df.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            Total_Quantity=("Quantity", "sum"),
            Total_Revenue=("Revenue", "sum"),
            Selling_Days=("InvoiceDate", lambda s: s.dt.date.nunique()),
        )
    )
    activity = activity[
        ~activity["Description"].fillna("").str.contains(r"POSTAGE|DOTCOM|MANUAL", case=False, regex=True)
    ]
    return activity.sort_values("Selling_Days", ascending=False).head(top_n).reset_index(drop=True)


def build_forecast_features(daily_series: pd.Series) -> pd.DataFrame:
    """Build lag, rolling-mean, and calendar features matching model training."""
    model_data = daily_series.to_frame(name="Demand").copy()
    model_data["lag_1"] = model_data["Demand"].shift(1)
    model_data["lag_7"] = model_data["Demand"].shift(7)
    model_data["lag_14"] = model_data["Demand"].shift(14)
    model_data["rolling_mean_7"] = model_data["Demand"].shift(1).rolling(7).mean()
    model_data["rolling_mean_14"] = model_data["Demand"].shift(1).rolling(14).mean()
    model_data["day_of_week"] = model_data.index.day_of_week
    model_data["month"] = model_data.index.month
    return model_data.dropna()


def evaluate_recent_window(
    daily_series: pd.Series,
    model: Any,
    test_days: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare Naive, 7-Day Moving Average, and saved Random Forest on the last N days."""
    feature_df = build_forecast_features(daily_series)
    if len(feature_df) <= test_days:
        raise ValueError("Not enough historical observations to evaluate the requested test window.")

    eval_df = feature_df.iloc[-test_days:].copy()
    actual = eval_df["Demand"]
    naive_pred = daily_series.shift(1).loc[eval_df.index]
    ma7_pred = daily_series.shift(1).rolling(7).mean().loc[eval_df.index]
    rf_pred = np.maximum(model.predict(eval_df[EXPECTED_MODEL_FEATURES]), 0)

    predictions_df = pd.DataFrame(
        {
            "Date": eval_df.index,
            "Actual_Demand": actual.values,
            "Naive_Forecast": naive_pred.values,
            "Moving_Avg_7D": np.round(ma7_pred.values, 2),
            "Random_Forest_Prediction": np.round(rf_pred, 2),
        }
    )

    naive_mae, naive_wape = calculate_mae_wape(actual, naive_pred)
    ma_mae, ma_wape = calculate_mae_wape(actual, ma7_pred)
    rf_mae, rf_wape = calculate_mae_wape(actual, rf_pred)

    metrics_df = pd.DataFrame(
        {
            "Model": ["Naive Forecast", "7-Day Moving Average", "Saved Random Forest"],
            "MAE": [naive_mae, ma_mae, rf_mae],
            "WAPE (%)": [naive_wape, ma_wape, rf_wape],
        }
    )
    return predictions_df, metrics_df


def forecast_future_demand(
    daily_series: pd.Series,
    model: Any,
    horizon_days: int = 7,
) -> pd.DataFrame:
    """Run recursive multi-day demand forecasting using the saved Random Forest model."""
    if len(daily_series) < 14:
        raise ValueError("At least 14 days of historical data are required to compute lag_14 features.")
    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1.")

    history = daily_series.copy().astype(float).sort_index()
    future_dates = pd.date_range(
        start=history.index.max() + pd.Timedelta(days=1),
        periods=horizon_days,
        freq="D",
    )

    rows = []
    for future_date in future_dates:
        features_next = pd.DataFrame(
            [
                {
                    "lag_1": float(history.iloc[-1]),
                    "lag_7": float(history.iloc[-7]),
                    "lag_14": float(history.iloc[-14]),
                    "rolling_mean_7": float(history.iloc[-7:].mean()),
                    "rolling_mean_14": float(history.iloc[-14:].mean()),
                    "day_of_week": int(future_date.day_of_week),
                    "month": int(future_date.month),
                }
            ]
        )[EXPECTED_MODEL_FEATURES]

        raw_pred = float(model.predict(features_next)[0])
        pred = max(0.0, raw_pred)
        rows.append(
            {
                "Date": future_date,
                "Predicted_Demand": int(round(pred)),
                "Predicted_Demand_Raw": round(pred, 2),
                "Day_Name": future_date.strftime("%A"),
            }
        )
        # Feed unrounded prediction back into history, matching notebook Cell 24
        history.loc[future_date] = pred

    return pd.DataFrame(rows)

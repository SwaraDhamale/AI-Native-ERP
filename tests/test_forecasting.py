"""Tests for forecasting pipeline, model loading, and dataset validation."""

from __future__ import annotations

import pandas as pd

from src.evaluation import EXPECTED_MODEL_FEATURES, validate_project_outputs
from src.forecasting import (
    evaluate_recent_window,
    forecast_future_demand,
    get_product_daily_series,
    load_forecasting_model,
    load_model_comparison,
    load_saved_next_7_days,
)
from src.preprocessing import compute_monthly_revenue, load_cleaned_retail


def test_project_outputs_integrity() -> None:
    summary = validate_project_outputs()
    assert summary["cleaned_rows"] == 524_878
    assert summary["combined_rows"] == 524_878
    assert summary["unique_invoices_cleaned"] == 19_960
    assert summary["unique_products_cleaned"] == 3_922
    assert summary["unique_flagged_invoices_combined"] == 2_826
    assert summary["invoice_anomalies_rows"] == 2_826
    assert summary["missing_anomaly_reasons"] == 0
    assert summary["model_features_match"] is True


def test_model_comparison_best_is_random_forest() -> None:
    comparison = load_model_comparison()
    best = comparison.sort_values("MAE").iloc[0]
    assert best["Model"] == "Random Forest"
    assert float(best["MAE"]) == 94.97


def test_forecast_matches_saved_7_day_output() -> None:
    model = load_forecasting_model()
    assert list(model.feature_names_in_) == EXPECTED_MODEL_FEATURES

    series = get_product_daily_series(stock_code="85123A")
    forecast = forecast_future_demand(series, model, horizon_days=7)
    saved = load_saved_next_7_days()

    assert len(forecast) == 7
    assert (forecast["Predicted_Demand"].values == saved["Predicted_Demand"].values).all()
    assert pd.to_datetime(forecast["Date"]).equals(pd.to_datetime(saved["Date"]))


def test_recent_window_evaluation_runs() -> None:
    model = load_forecasting_model()
    series = get_product_daily_series(stock_code="85123A")
    preds, metrics = evaluate_recent_window(series, model, test_days=30)
    assert len(preds) == 30
    assert set(metrics["Model"]) == {"Naive Forecast", "7-Day Moving Average", "Saved Random Forest"}


def test_monthly_revenue_marks_partial_december_2011() -> None:
    df = load_cleaned_retail()
    monthly_all = compute_monthly_revenue(df, exclude_partial_december=False)
    monthly_full = compute_monthly_revenue(df, exclude_partial_december=True)

    assert len(monthly_all) == 13
    assert len(monthly_full) == 12
    assert bool(monthly_all.iloc[-1]["Is_Partial"]) is True
    assert "Partial" in monthly_all.iloc[-1]["Month_Label"]

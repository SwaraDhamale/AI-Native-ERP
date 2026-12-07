"""Tests for anomaly detection reports, filters, and dashboard module checks."""

from __future__ import annotations

import importlib

from src.anomaly_detection import (
    compute_anomaly_overview,
    filter_invoice_anomalies,
    get_invoice_line_items,
    get_top_product_alerts,
    load_anomaly_reason_summary,
    load_combined_anomaly_report,
    load_invoice_anomalies,
)
from src.preprocessing import (
    compute_country_performance,
    compute_daily_revenue,
    compute_executive_kpis,
    compute_top_products,
    load_cleaned_retail,
)


def test_anomaly_counts_and_invoice_lookup() -> None:
    combined_df = load_combined_anomaly_report()
    invoice_df = load_invoice_anomalies()
    reasons_df = load_anomaly_reason_summary()

    overview = compute_anomaly_overview(combined_df, invoice_df)
    assert overview["total_transactions"] == 524_878
    assert overview["global_quantity_alerts"] == 27_111
    assert overview["product_quantity_alerts"] == 40_639
    assert overview["unusual_invoices"] == 2_826
    assert overview["unique_flagged_invoices_combined"] == 2_826
    assert len(reasons_df) == 4

    filtered = filter_invoice_anomalies(
        invoice_df,
        selected_reasons=["Unusually High Revenue"],
        search_invoice="581483",
    )
    assert len(filtered) == 1

    items = get_invoice_line_items(combined_df, "581483")
    assert not items.empty
    assert float(items["Revenue"].sum()) > 100_000

    top_alerts = get_top_product_alerts(combined_df, top_n=10)
    assert len(top_alerts) == 10


def test_business_analytics_helpers_and_app_import() -> None:
    df = load_cleaned_retail()
    kpis = compute_executive_kpis(df)
    assert kpis["total_records"] == 524_878
    assert kpis["total_invoices"] == 19_960
    assert kpis["unique_products"] == 3_922
    assert kpis["dec_2011_days"] == 9

    countries = compute_country_performance(df, top_n=5)
    assert len(countries) == 5
    assert countries.iloc[0]["Country"] == "United Kingdom"

    top_products = compute_top_products(df, metric="Revenue", top_n=10, exclude_service_items=True)
    assert len(top_products) == 10

    daily = compute_daily_revenue(df)
    assert not daily.empty

    app_module = importlib.import_module("app")
    assert app_module.format_gbp(10_642_110.8) == "£10.64M"

"""Anomaly detection report loading, filtering, and invoice investigation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.evaluation import DATA_PROCESSED_DIR


def load_anomaly_reason_summary(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load summary counts of flagged invoices per anomaly reason."""
    return pd.read_csv(processed_dir / "anomaly_reason_summary.csv")


def load_invoice_anomalies(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load the 2,826 unusual invoices flagged by invoice-level IQR rules."""
    df = pd.read_csv(
        processed_dir / "invoice_anomalies.csv",
        dtype={"InvoiceNo": "string"},
    )
    df["Invoice_Date"] = pd.to_datetime(df["Invoice_Date"])
    return df


def load_combined_anomaly_report(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load the full 524,878-row combined transaction and invoice anomaly report."""
    df = pd.read_csv(
        processed_dir / "combined_anomaly_report.csv",
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "Description": "string",
            "Country": "string",
            "Anomaly_Reasons": "string",
        },
        low_memory=False,
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def compute_anomaly_overview(
    combined_df: pd.DataFrame,
    invoice_df: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize transaction-level, product-level, and invoice-level anomaly counts."""
    total_rows = len(combined_df)
    total_invoices = int(combined_df["InvoiceNo"].nunique())
    unique_flagged_invoices = int(
        combined_df.loc[combined_df["Is_Invoice_Anomaly"] == True, "InvoiceNo"].nunique()  # noqa: E712
    )
    return {
        "total_transactions": total_rows,
        "total_invoices": total_invoices,
        "global_quantity_alerts": int(combined_df["Quantity_Anomaly"].sum()),
        "global_revenue_alerts": int(combined_df["Revenue_Anomaly"].sum()),
        "global_combined_alerts": int(combined_df["Is_Anomaly"].sum()),
        "product_quantity_alerts": int(combined_df["Product_Quantity_Anomaly"].sum()),
        "unusual_invoices": len(invoice_df),
        "unique_flagged_invoices_combined": unique_flagged_invoices,
        "flagged_invoice_pct": round((unique_flagged_invoices / total_invoices) * 100, 2)
        if total_invoices
        else 0.0,
        "flagged_transaction_rows": int(combined_df["Is_Invoice_Anomaly"].sum()),
    }


def filter_invoice_anomalies(
    invoice_df: pd.DataFrame,
    selected_reasons: list[str] | None = None,
    min_revenue: float = 0.0,
    min_quantity: int = 0,
    search_invoice: str = "",
) -> pd.DataFrame:
    """Filter unusual invoices by anomaly reason, thresholds, and invoice number."""
    filtered = invoice_df.copy()
    if selected_reasons:
        mask = pd.Series(False, index=filtered.index)
        for reason in selected_reasons:
            mask = mask | filtered["Anomaly_Reasons"].fillna("").str.contains(reason, regex=False)
        filtered = filtered[mask]

    if min_revenue > 0:
        filtered = filtered[filtered["Total_Invoice_Revenue"] >= min_revenue]
    if min_quantity > 0:
        filtered = filtered[filtered["Total_Invoice_Quantity"] >= min_quantity]
    if search_invoice.strip():
        query = search_invoice.strip()
        filtered = filtered[filtered["InvoiceNo"].astype(str).str.contains(query, case=False, na=False)]

    return filtered.sort_values("Total_Invoice_Revenue", ascending=False).reset_index(drop=True)


def get_invoice_line_items(combined_df: pd.DataFrame, invoice_no: str) -> pd.DataFrame:
    """Retrieve all transaction line items for a given invoice number."""
    mask = combined_df["InvoiceNo"].astype(str).str.strip() == str(invoice_no).strip()
    cols = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "UnitPrice",
        "Revenue",
        "Country",
        "InvoiceDate",
        "Quantity_Anomaly",
        "Revenue_Anomaly",
        "Product_Quantity_Anomaly",
        "Product_Upper_Limit",
        "Anomaly_Reasons",
    ]
    return combined_df.loc[mask, cols].sort_values("Revenue", ascending=False).reset_index(drop=True)


def get_top_product_alerts(combined_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Summarize products generating the most product-wise IQR quantity alerts."""
    flagged = combined_df[combined_df["Product_Quantity_Anomaly"] == True]  # noqa: E712
    summary = (
        flagged.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            Alert_Count=("Quantity", "size"),
            Max_Quantity=("Quantity", "max"),
            Avg_Quantity=("Quantity", "mean"),
            Upper_Limit=("Product_Upper_Limit", "first"),
            Total_Alert_Revenue=("Revenue", "sum"),
        )
        .sort_values("Alert_Count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    summary["Avg_Quantity"] = summary["Avg_Quantity"].round(1)
    return summary

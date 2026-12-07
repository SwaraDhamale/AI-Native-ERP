"""Data loading, KPI computation, and business analytics helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from src.evaluation import DATA_PROCESSED_DIR, FIGURES_DIR

SERVICE_PRODUCT_PATTERN = r"POSTAGE|DOTCOM|MANUAL"


def load_cleaned_retail(processed_dir: Path = DATA_PROCESSED_DIR) -> pd.DataFrame:
    """Load the cleaned online retail dataset with explicit column types."""
    df = pd.read_csv(
        processed_dir / "cleaned_online_retail.csv",
        dtype={
            "InvoiceNo": "string",
            "StockCode": "string",
            "Description": "string",
            "Country": "string",
        },
        low_memory=False,
    )
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def compute_executive_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute top-level executive KPIs and dataset date coverage."""
    date_min = df["InvoiceDate"].min()
    date_max = df["InvoiceDate"].max()
    dec_2011_mask = (df["InvoiceDate"].dt.year == 2011) & (df["InvoiceDate"].dt.month == 12)
    dec_2011_days = int(df.loc[dec_2011_mask, "InvoiceDate"].dt.day.max()) if dec_2011_mask.any() else 0

    total_revenue = float(df["Revenue"].sum())
    total_invoices = int(df["InvoiceNo"].nunique())

    return {
        "total_records": len(df),
        "total_revenue": total_revenue,
        "total_units": int(df["Quantity"].sum()),
        "total_invoices": total_invoices,
        "avg_order_value": total_revenue / total_invoices if total_invoices else 0.0,
        "unique_products": int(df["StockCode"].nunique()),
        "unique_customers": int(df["CustomerID"].dropna().nunique()),
        "unique_countries": int(df["Country"].nunique()),
        "date_min": date_min,
        "date_max": date_max,
        "dec_2011_days": dec_2011_days,
    }


def compute_monthly_revenue(df: pd.DataFrame, exclude_partial_december: bool = False) -> pd.DataFrame:
    """Aggregate monthly revenue, units, and invoices with clean labels and partial-month flag."""
    working = df.copy()
    working["Month_Start"] = working["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

    monthly = (
        working.groupby("Month_Start", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Active_Days=("InvoiceDate", lambda s: s.dt.date.nunique()),
            Max_Day=("InvoiceDate", lambda s: s.dt.day.max()),
        )
        .sort_values("Month_Start")
    )

    last_month = monthly["Month_Start"].max()
    monthly["Is_Partial"] = (monthly["Month_Start"] == last_month) & (monthly["Max_Day"] < 28)
    monthly["Month_Label"] = monthly.apply(
        lambda r: (
            f"{r['Month_Start'].strftime('%b %Y')} (Partial: 1-{int(r['Max_Day'])} Dec)"
            if r["Is_Partial"]
            else r["Month_Start"].strftime("%b %Y")
        ),
        axis=1,
    )
    monthly["Month_Short"] = monthly["Month_Start"].dt.strftime("%b %Y")

    if exclude_partial_december:
        monthly = monthly[~monthly["Is_Partial"]].copy()

    return monthly.reset_index(drop=True)


def compute_country_performance(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Aggregate revenue, units, and invoices by country."""
    total_revenue = float(df["Revenue"].sum())
    country_df = (
        df.groupby("Country", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Units_Sold=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("Revenue", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    country_df["Revenue_Share_Pct"] = (
        (country_df["Revenue"] / total_revenue) * 100 if total_revenue > 0 else 0.0
    )
    return country_df


def compute_top_products(
    df: pd.DataFrame,
    metric: str = "Revenue",
    top_n: int = 10,
    exclude_service_items: bool = False,
) -> pd.DataFrame:
    """Return top products ranked by Revenue or Quantity."""
    working = df
    if exclude_service_items:
        working = df[
            ~df["Description"].fillna("").str.contains(SERVICE_PRODUCT_PATTERN, case=False, regex=True)
        ]

    sort_col = "Revenue" if metric == "Revenue" else "Quantity"
    products = (
        working.groupby(["StockCode", "Description"], as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
        )
        .sort_values(sort_col, ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return products


def compute_daily_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily revenue, units, and invoice counts."""
    daily = (
        df.assign(Date=df["InvoiceDate"].dt.floor("D"))
        .groupby("Date", as_index=False)
        .agg(
            Revenue=("Revenue", "sum"),
            Quantity=("Quantity", "sum"),
            Invoices=("InvoiceNo", "nunique"),
        )
        .sort_values("Date")
        .reset_index(drop=True)
    )
    return daily


def generate_static_charts(
    df: pd.DataFrame,
    invoice_anomalies: pd.DataFrame,
    reason_summary: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[Path, Path]:
    """Generate corrected static PNG charts for reports and documentation."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Corrected Monthly Revenue Trend with clear date formatting and Dec 2011 partial annotation
    monthly = compute_monthly_revenue(df, exclude_partial_december=False)
    full_months = monthly[~monthly["Is_Partial"]]
    partial_months = monthly[monthly["Is_Partial"]]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(
        full_months["Month_Start"],
        full_months["Revenue"] / 1e6,
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Complete Months",
    )
    if not partial_months.empty and not full_months.empty:
        bridge = pd.concat([full_months.iloc[[-1]], partial_months])
        ax.plot(
            bridge["Month_Start"],
            bridge["Revenue"] / 1e6,
            linestyle="--",
            marker="o",
            linewidth=2.0,
            color="#d62728",
            label="Partial Month (Dec 1-9, 2011)",
        )
        last_row = partial_months.iloc[-1]
        ax.annotate(
            f"Dec 2011 (Partial: 1-{int(last_row['Max_Day'])} Dec)\n£{last_row['Revenue'] / 1e3:,.1f}K",
            xy=(last_row["Month_Start"], last_row["Revenue"] / 1e6),
            xytext=(-195, -5),
            textcoords="offset points",
            arrowprops={"arrowstyle": "->", "color": "#d62728"},
            fontsize=9,
            fontweight="bold",
            color="#d62728",
            bbox={"boxstyle": "round,pad=0.3", "fc": "#fff5f5", "ec": "#d62728", "alpha": 0.92},
        )

    ax.set_title("Monthly Revenue Trend (Dec 2010 - Dec 2011)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Month", fontsize=10)
    ax.set_ylabel("Revenue (£ Millions)", fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=40, ha="right")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left")
    fig.tight_layout()
    monthly_chart_path = figures_dir / "monthly_revenue_trend.png"
    fig.savefig(monthly_chart_path, dpi=180)
    plt.close(fig)

    # 2. Invoice Anomaly Analysis static figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sorted_reasons = reason_summary.sort_values("Number_of_Invoices", ascending=True)
    axes[0].barh(sorted_reasons["Anomaly_Reason"], sorted_reasons["Number_of_Invoices"], color="#2c7fb8")
    axes[0].set_title("Flagged Invoices by Anomaly Reason", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Number of Invoices")
    axes[0].set_xlim(0, sorted_reasons["Number_of_Invoices"].max() * 1.15)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(sorted_reasons["Number_of_Invoices"]):
        axes[0].text(val + 20, idx, f"{int(val):,}", va="center", fontsize=9)

    axes[1].scatter(
        invoice_anomalies["Total_Invoice_Quantity"],
        invoice_anomalies["Total_Invoice_Revenue"],
        alpha=0.45,
        s=18,
        color="#d95f02",
    )
    axes[1].set_xscale("symlog")
    axes[1].set_yscale("symlog")
    axes[1].set_title("Unusual Invoices: Quantity vs Revenue (Log Scale)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Total Invoice Quantity")
    axes[1].set_ylabel("Total Invoice Revenue (£)")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Invoice-Level Statistical Anomaly Analysis (2,826 Unusual Invoices — Statistical Outliers Only)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    anomaly_chart_path = figures_dir / "invoice_anomaly_analysis.png"
    fig.savefig(anomaly_chart_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return monthly_chart_path, anomaly_chart_path

"""Predictive Business Intelligence — Interactive Streamlit Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anomaly_detection import (
    compute_anomaly_overview,
    filter_invoice_anomalies,
    get_invoice_line_items,
    get_top_product_alerts,
    load_anomaly_reason_summary,
    load_combined_anomaly_report,
    load_invoice_anomalies,
)
from src.forecasting import (
    evaluate_recent_window,
    forecast_future_demand,
    get_product_daily_series,
    get_top_forecastable_products,
    load_daily_product_demand,
    load_forecasting_model,
    load_model_comparison,
)
from src.preprocessing import (
    compute_country_performance,
    compute_daily_revenue,
    compute_executive_kpis,
    compute_monthly_revenue,
    compute_top_products,
    load_cleaned_retail,
)

st.set_page_config(
    page_title="Predictive Business Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading cleaned retail dataset...")
def get_cleaned_data() -> pd.DataFrame:
    return load_cleaned_retail()


@st.cache_data(show_spinner="Loading daily product demand...")
def get_daily_demand() -> pd.DataFrame:
    return load_daily_product_demand()


@st.cache_data(show_spinner="Loading anomaly reports...")
def get_anomaly_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        load_combined_anomaly_report(),
        load_invoice_anomalies(),
        load_anomaly_reason_summary(),
    )


@st.cache_resource(show_spinner="Loading Random Forest model...")
def get_rf_model():
    return load_forecasting_model()


@st.cache_data
def get_comparison_table() -> pd.DataFrame:
    return load_model_comparison()


def format_gbp(amount: float) -> str:
    """Format monetary values cleanly in GBP."""
    if abs(amount) >= 1_000_000:
        return f"£{amount / 1_000_000:,.2f}M"
    if abs(amount) >= 1_000:
        return f"£{amount:,.0f}"
    return f"£{amount:,.2f}"


def render_executive_overview(df: pd.DataFrame, combined_df: pd.DataFrame, invoice_df: pd.DataFrame) -> None:
    st.title("Executive Overview")
    st.caption(
        "End-to-end summary of cleaned Online Retail transactions, demand forecasting performance, "
        "and statistical anomaly detection."
    )

    kpis = compute_executive_kpis(df)
    anomaly_summary = compute_anomaly_overview(combined_df, invoice_df)
    comparison_df = get_comparison_table()
    best_model = comparison_df.sort_values("MAE").iloc[0]

    st.info(
        f"**Dataset Coverage:** {kpis['date_min'].strftime('%d %b %Y')} to "
        f"{kpis['date_max'].strftime('%d %b %Y')} "
        f"({kpis['total_records']:,} cleaned records). Note: **December 2011** contains partial data "
        f"(1–{kpis['dec_2011_days']} Dec 2011)."
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Revenue", format_gbp(kpis["total_revenue"]), f"£{kpis['total_revenue']:,.2f}")
    col2.metric("Total Units Sold", f"{kpis['total_units']:,}")
    col3.metric("Total Invoices", f"{kpis['total_invoices']:,}", f"Avg £{kpis['avg_order_value']:,.2f}/inv")
    col4.metric("Products Analysed", f"{kpis['unique_products']:,}", f"{kpis['unique_countries']} countries")
    col5.metric(
        "Best Forecast Model",
        str(best_model["Model"]),
        f"MAE {best_model['MAE']:.2f} | WAPE {best_model['WAPE (%)']:.2f}%",
    )

    st.divider()

    left, right = st.columns([2, 1])
    with left:
        exclude_dec = st.checkbox(
            "Exclude partial December 2011 from monthly trend",
            value=False,
            key="exec_exclude_dec",
        )
        monthly = compute_monthly_revenue(df, exclude_partial_december=exclude_dec)
        fig = px.line(
            monthly,
            x="Month_Short",
            y="Revenue",
            markers=True,
            title="Monthly Revenue Trend",
            labels={"Month_Short": "Month", "Revenue": "Revenue (£)"},
            hover_data={"Month_Label": True, "Invoices": ":,", "Units_Sold": ":,"},
        )
        fig.update_traces(line=dict(width=3, color="#1f77b4"), marker=dict(size=8))
        partial_rows = monthly[monthly["Is_Partial"]]
        if not partial_rows.empty:
            p = partial_rows.iloc[-1]
            fig.add_annotation(
                x=p["Month_Short"],
                y=p["Revenue"],
                text=f"Partial (1-{int(p['Max_Day'])} Dec)",
                showarrow=True,
                arrowhead=2,
                ay=-35,
                bgcolor="#fff5f5",
                bordercolor="#d62728",
                font=dict(color="#d62728"),
            )
        fig.update_layout(height=410, xaxis_tickangle=-35, margin=dict(t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Anomaly Detection Snapshot")
        st.metric("Unusual Invoices Flagged", f"{anomaly_summary['unusual_invoices']:,}", f"{anomaly_summary['flagged_invoice_pct']}% of invoices")
        st.metric("Global IQR Quantity Alerts", f"{anomaly_summary['global_quantity_alerts']:,}")
        st.metric("Product-Wise Quantity Alerts", f"{anomaly_summary['product_quantity_alerts']:,}")
        st.warning(
            "Anomaly alerts highlight **statistical outliers** (IQR thresholds), "
            "not confirmed fraud or operational errors."
        )

    st.subheader("Top Markets by Revenue")
    countries = compute_country_performance(df, top_n=8)
    countries["Revenue_GBP"] = countries["Revenue"].map(lambda v: f"£{v:,.2f}")
    countries["Share (%)"] = countries["Revenue_Share_Pct"].map(lambda v: f"{v:.2f}%")
    st.dataframe(
        countries[["Country", "Revenue_GBP", "Share (%)", "Units_Sold", "Invoices", "Customers"]],
        use_container_width=True,
        hide_index=True,
    )


def render_business_analytics(df: pd.DataFrame) -> None:
    st.title("Business Analytics")
    st.caption("Explore revenue seasonality, geographic distribution, top-performing products, and daily sales.")

    with st.sidebar:
        st.subheader("Analytics Filters")
        all_countries = sorted(df["Country"].dropna().unique().tolist())
        country_mode = st.radio("Country Scope", ["All Countries", "Exclude United Kingdom", "Custom Selection"])
        if country_mode == "Exclude United Kingdom":
            selected_countries = [c for c in all_countries if c != "United Kingdom"]
        elif country_mode == "Custom Selection":
            selected_countries = st.multiselect(
                "Select Countries",
                options=all_countries,
                default=["United Kingdom", "Netherlands", "EIRE", "Germany", "France"],
            )
        else:
            selected_countries = all_countries

        exclude_service = st.checkbox("Exclude service items (POSTAGE, DOTCOM, MANUAL)", value=True)
        exclude_partial_dec = st.checkbox("Exclude partial December 2011", value=False)
        top_n = st.slider("Top N items to display", min_value=5, max_value=25, value=10)

    filtered_df = df[df["Country"].isin(selected_countries)] if selected_countries else df.iloc[0:0]
    if filtered_df.empty:
        st.warning("No records match the current country filter. Please select at least one country.")
        return

    monthly = compute_monthly_revenue(filtered_df, exclude_partial_december=exclude_partial_dec)
    daily = compute_daily_revenue(filtered_df)
    country_perf = compute_country_performance(filtered_df, top_n=top_n)

    c1, c2, c3 = st.columns(3)
    c1.metric("Filtered Revenue", format_gbp(float(filtered_df["Revenue"].sum())))
    c2.metric("Filtered Units Sold", f"{int(filtered_df['Quantity'].sum()):,}")
    c3.metric("Filtered Invoices", f"{int(filtered_df['InvoiceNo'].nunique()):,}")

    tab_rev, tab_country, tab_prod, tab_daily = st.tabs(
        ["Monthly Revenue", "Country Performance", "Top Products", "Daily Sales"]
    )

    with tab_rev:
        fig_m = go.Figure()
        full_m = monthly[~monthly["Is_Partial"]]
        part_m = monthly[monthly["Is_Partial"]]
        fig_m.add_trace(
            go.Bar(
                x=full_m["Month_Short"],
                y=full_m["Revenue"],
                name="Complete Months",
                marker_color="#2c7fb8",
                hovertemplate="%{x}<br>Revenue: £%{y:,.2f}<extra></extra>",
            )
        )
        if not part_m.empty:
            fig_m.add_trace(
                go.Bar(
                    x=part_m["Month_Short"],
                    y=part_m["Revenue"],
                    name="Partial Month (1–9 Dec 2011)",
                    marker_color="#d95f02",
                    hovertemplate="%{x} (Partial)<br>Revenue: £%{y:,.2f}<extra></extra>",
                )
            )
        fig_m.update_layout(
            title="Monthly Revenue Breakdown (Complete vs Partial Month)",
            xaxis_title="Month",
            yaxis_title="Revenue (£)",
            xaxis_tickangle=-35,
            height=430,
        )
        st.plotly_chart(fig_m, use_container_width=True)
        st.dataframe(
            monthly[["Month_Label", "Revenue", "Units_Sold", "Invoices", "Active_Days"]],
            use_container_width=True,
            hide_index=True,
        )

    with tab_country:
        fig_c = px.bar(
            country_perf.sort_values("Revenue", ascending=True),
            x="Revenue",
            y="Country",
            orientation="h",
            title=f"Top {len(country_perf)} Countries by Revenue",
            text_auto=".2s",
            color="Revenue",
            color_continuous_scale="Blues",
        )
        fig_c.update_layout(height=460, showlegend=False)
        st.plotly_chart(fig_c, use_container_width=True)
        st.dataframe(country_perf, use_container_width=True, hide_index=True)

    with tab_prod:
        metric_choice = st.radio("Rank products by", ["Revenue", "Quantity"], horizontal=True)
        top_products = compute_top_products(
            filtered_df,
            metric=metric_choice,
            top_n=top_n,
            exclude_service_items=exclude_service,
        )
        fig_p = px.bar(
            top_products.sort_values(metric_choice, ascending=True),
            x=metric_choice,
            y="Description",
            orientation="h",
            title=f"Top {len(top_products)} Products by {metric_choice}",
            hover_data=["StockCode", "Invoices"],
            color=metric_choice,
            color_continuous_scale="Teal",
        )
        fig_p.update_layout(height=480)
        st.plotly_chart(fig_p, use_container_width=True)
        st.dataframe(top_products, use_container_width=True, hide_index=True)

    with tab_daily:
        fig_d = px.line(
            daily,
            x="Date",
            y="Revenue",
            title="Daily Revenue Trajectory",
            labels={"Revenue": "Daily Revenue (£)"},
        )
        fig_d.update_layout(height=420)
        st.plotly_chart(fig_d, use_container_width=True)


def render_demand_forecasting(df: pd.DataFrame, daily_demand_df: pd.DataFrame) -> None:
    st.title("Demand Forecasting")
    st.caption(
        "Model benchmark evaluation and recursive multi-day demand forecasting powered by the saved "
        "Random Forest Regressor (`models/demand_forecasting_model.pkl`)."
    )

    model = get_rf_model()
    comparison_df = get_comparison_table()

    st.subheader("1. Model Comparison (30-Day Holdout Benchmark on Product 85123A)")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fig_cmp = px.bar(
            comparison_df.sort_values("MAE", ascending=True),
            x="Model",
            y="MAE",
            text="MAE",
            color="Model",
            title="Forecast Error Comparison (Lower MAE is Better)",
        )
        fig_cmp.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig_cmp.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_cmp, use_container_width=True)
    with c2:
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        st.success(
            "**Random Forest** achieved the lowest error (**MAE = 94.97**, **WAPE = 73.76%**), "
            "outperforming Naive Forecast (124.70), 7-Day Moving Average (105.47), and Gradient Boosting (137.09)."
        )

    st.divider()
    st.subheader("2. Interactive Demand Forecast")

    top_products = get_top_forecastable_products(df, top_n=20)

    product_options = {
        str(row["StockCode"]): str(row["StockCode"])
        for _, row in top_products.iterrows()
    }

    selected_label = st.selectbox(
        "Select Product (StockCode)",
        options=list(product_options.keys()),
        index=0
    )
    selected_code = product_options[selected_label]

    col_sel, col_hor, col_hist = st.columns([2, 1, 1])

    with col_hor:
        horizon_days = st.slider(
            "Forecast Horizon (Days)",
            min_value=1, max_value=30, value=7
        )

    with col_hist:
        history_window = st.slider(
            "Historical Window Shown (Days)",
            min_value=14, max_value=120, value=45
        )

    if selected_code != "85123A":
        st.info(
            "Note: The saved Random Forest model was trained on `85123A` daily demand patterns. "
            "Predictions for other products apply the same lag and rolling-mean feature pipeline."
        )

    daily_series = get_product_daily_series(daily_demand_df=daily_demand_df, stock_code=selected_code)
    forecast_df = forecast_future_demand(daily_series, model, horizon_days=horizon_days)

    recent_hist = daily_series.iloc[-history_window:]
    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=recent_hist.index,
            y=recent_hist.values,
            mode="lines+markers",
            name="Historical Demand",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=5),
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=forecast_df["Date"],
            y=forecast_df["Predicted_Demand"],
            mode="lines+markers",
            name=f"Random Forest Forecast ({horizon_days}d)",
            line=dict(color="#d62728", width=2.5, dash="dash"),
            marker=dict(size=8),
        )
    )
    fig_fc.update_layout(
        title=f"Historical & {horizon_days}-Day Forecasted Demand — {selected_code}",
        xaxis_title="Date",
        yaxis_title="Daily Demand (Units)",
        height=430,
    )
    st.plotly_chart(fig_fc, use_container_width=True)

    f_col1, f_col2 = st.columns([1.2, 1])
    with f_col1:
        display_fc = forecast_df.copy()
        display_fc["Date"] = display_fc["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(display_fc[["Date", "Day_Name", "Predicted_Demand"]], use_container_width=True, hide_index=True)
        st.download_button(
            label="Download Forecast CSV",
            data=display_fc.to_csv(index=False).encode("utf-8"),
            file_name=f"forecast_{selected_code}_{horizon_days}d.csv",
            mime="text/csv",
        )
    with f_col2:
        st.metric("Total Predicted Demand", f"{int(forecast_df['Predicted_Demand'].sum()):,} units")
        st.metric("Daily Average Forecast", f"{forecast_df['Predicted_Demand'].mean():.1f} units/day")
        try:
            preds_df, recent_metrics = evaluate_recent_window(daily_series, model, test_days=30)
            st.caption("Recent 30-day window check (in-sample for 85123A):")
            st.dataframe(recent_metrics, use_container_width=True, hide_index=True)
        except ValueError as err:
            st.warning(str(err))


def render_anomaly_detection(
    combined_df: pd.DataFrame,
    invoice_df: pd.DataFrame,
    reason_summary: pd.DataFrame,
) -> None:
    st.title("Anomaly Detection & Invoice Investigation")
    st.warning(
        "**Important Distinction:** Anomaly alerts represent **statistical outliers** identified using "
        "Interquartile Range (IQR) thresholds — they are **not** confirmed fraud or data errors."
    )

    summary = compute_anomaly_overview(combined_df, invoice_df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Combined Report Rows", f"{summary['total_transactions']:,}")
    k2.metric("Global IQR Quantity Alerts", f"{summary['global_quantity_alerts']:,}", f"{summary['global_combined_alerts']:,} qty/rev combined")
    k3.metric("Product-Wise Quantity Alerts", f"{summary['product_quantity_alerts']:,}")
    k4.metric("Unusual Invoices", f"{summary['unusual_invoices']:,}", f"{summary['flagged_invoice_pct']}% of {summary['total_invoices']:,}")

    st.divider()

    c_left, c_right = st.columns([1, 1.3])
    with c_left:
        st.subheader("Anomaly Reasons Breakdown")
        fig_reason = px.bar(
            reason_summary.sort_values("Number_of_Invoices", ascending=True),
            x="Number_of_Invoices",
            y="Anomaly_Reason",
            orientation="h",
            text="Number_of_Invoices",
            color="Number_of_Invoices",
            color_continuous_scale="Oranges",
            title="Flagged Invoices per Statistical Reason",
        )
        fig_reason.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_reason.update_layout(height=360, showlegend=False, xaxis_range=[0, reason_summary["Number_of_Invoices"].max() * 1.18])
        st.plotly_chart(fig_reason, use_container_width=True)
        st.dataframe(reason_summary, use_container_width=True, hide_index=True)

    with c_right:
        st.subheader("Filter Unusual Invoices")
        reason_options = reason_summary["Anomaly_Reason"].tolist()
        selected_reasons = st.multiselect("Anomaly Reasons", options=reason_options, default=reason_options)
        f1, f2, f3 = st.columns(3)
        with f1:
            min_rev = st.number_input("Min Invoice Revenue (£)", min_value=0.0, value=0.0, step=500.0)
        with f2:
            min_qty = st.number_input("Min Invoice Quantity", min_value=0, value=0, step=100)
        with f3:
            invoice_search = st.text_input("Search InvoiceNo", value="")

        filtered_invoices = filter_invoice_anomalies(
            invoice_df,
            selected_reasons=selected_reasons,
            min_revenue=min_rev,
            min_quantity=int(min_qty),
            search_invoice=invoice_search,
        )
        st.caption(f"Showing **{len(filtered_invoices):,}** matching unusual invoices (out of {len(invoice_df):,}).")

        positive_invoices = filtered_invoices[
            (filtered_invoices["Total_Invoice_Quantity"] > 0)
            & (filtered_invoices["Total_Invoice_Revenue"] > 0)
        ]
        fig_scatter = px.scatter(
            positive_invoices.head(1500),
            x="Total_Invoice_Quantity",
            y="Total_Invoice_Revenue",
            color="Unique_Products",
            hover_data=["InvoiceNo", "Anomaly_Reasons", "Total_Line_Items"],
            log_x=True,
            log_y=True,
            title="Unusual Invoices: Quantity vs Revenue (Log Scale, top 1,500 filtered)",
        )
        fig_scatter.update_layout(height=350)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Flagged Invoices Table")
    st.dataframe(
        filtered_invoices[
            [
                "InvoiceNo",
                "Invoice_Date",
                "Total_Invoice_Revenue",
                "Total_Invoice_Quantity",
                "Unique_Products",
                "Total_Line_Items",
                "Anomaly_Reasons",
            ]
        ].head(200),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Inspect Individual Invoice Line Items")
    if not filtered_invoices.empty:
        invoice_choices = filtered_invoices["InvoiceNo"].astype(str).head(100).tolist()
        selected_invoice = st.selectbox("Select an InvoiceNo to inspect line items", options=invoice_choices)
        line_items = get_invoice_line_items(combined_df, selected_invoice)
        st.write(
            f"**Invoice {selected_invoice}** — {len(line_items)} line items | "
            f"Total Quantity: **{int(line_items['Quantity'].sum()):,}** | "
            f"Total Revenue: **£{line_items['Revenue'].sum():,.2f}**"
        )
        st.dataframe(line_items, use_container_width=True, hide_index=True)

    with st.expander("Top Products Generating Product-Wise IQR Quantity Alerts"):
        st.dataframe(get_top_product_alerts(combined_df, top_n=15), use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.title("Predictive BI")
    st.sidebar.caption("BE Project Dashboard")
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Executive Overview",
            "2. Business Analytics",
            "3. Demand Forecasting",
            "4. Anomaly Detection",
        ],
    )

    df = get_cleaned_data()

    if page == "1. Executive Overview":
        combined_df, invoice_df, _ = get_anomaly_data()
        render_executive_overview(df, combined_df, invoice_df)
    elif page == "2. Business Analytics":
        render_business_analytics(df)
    elif page == "3. Demand Forecasting":
        daily_demand_df = get_daily_demand()
        render_demand_forecasting(df, daily_demand_df)
    else:
        combined_df, invoice_df, reason_summary = get_anomaly_data()
        render_anomaly_detection(combined_df, invoice_df, reason_summary)


if __name__ == "__main__":
    main()

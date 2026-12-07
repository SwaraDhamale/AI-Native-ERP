# Predictive Business Intelligence

An end-to-end retail analytics, demand forecasting, and statistical anomaly detection application built on the cleaned Online Retail dataset (`524,878` records, `19,960` invoices, `3,922` products, `£10.64M` total revenue).

## Project Structure

```text
Predictive_Business_Intelligence/
├── app.py                              # Interactive 4-section Streamlit + Plotly dashboard
├── requirements.txt                    # Python dependencies
├── data/
│   ├── raw/                            # Original raw datasets
│   └── processed/                      # Cleaned datasets, forecasts, and anomaly reports
├── models/
│   └── demand_forecasting_model.pkl    # Persisted Random Forest Regressor (MAE: 94.97)
├── notebooks/                          # Exploratory, cleaning, forecasting & anomaly notebooks
├── reports/
│   └── figures/                        # Corrected static charts for reports & viva
├── src/
│   ├── preprocessing.py                # Data loading, KPIs, monthly/country/product analytics
│   ├── forecasting.py                  # Feature pipeline, model loading, recursive forecasts
│   ├── anomaly_detection.py            # Anomaly report loading, filtering, invoice inspection
│   └── evaluation.py                   # MAE/WAPE metrics & output artifact validation
└── tests/
    ├── test_forecasting.py             # Output validation, model & forecast parity tests
    └── test_anomalies.py               # Anomaly counts, invoice lookup & Streamlit AppTest
```

## Running the Dashboard

1. Activate the virtual environment and install dependencies (if not already installed):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Launch Streamlit:
   ```powershell
   streamlit run app.py
   ```

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_forecasting.py tests/test_anomalies.py -v
```

## Notes for Viva / Presentation

- **Partial Month Coverage:** Dataset transactions span `2010-12-01` to `2011-12-09`. December 2011 represents partial month data (9 days) and is explicitly annotated or toggleable in monthly revenue views.
- **Forecasting Model:** Random Forest (`n_estimators=200`, `max_depth=8`) outperformed Naive Forecast (`124.70`), 7-Day Moving Average (`105.47`), and Gradient Boosting (`137.09`) with `MAE = 94.97` (`WAPE = 73.76%`).
- **Anomaly Disclaimer:** Anomaly flags (`27,111` global IQR quantity alerts, `40,639` product-wise quantity alerts, `2,826` unusual invoices) represent **statistical outliers**, not confirmed fraud or data errors.

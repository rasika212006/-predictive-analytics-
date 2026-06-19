# Predictive Analytics Using Historical Data for Future Trend Forecasting

An end-to-end data science and forecasting project designed to predict monthly retail sales revenue. The pipeline includes data simulation, missing value imputation, outlier winsorization, lag/rolling feature engineering, and a performance comparison of machine learning regression models (Linear Regression, Random Forest, Gradient Boosting) against classical time-series models (ARIMA).

---

## Folder Structure

```
predictive-analytics/
│
├── README.md                 # Project summary and running instructions
├── generate_data.py          # Script simulating 5 years of historical sales
├── forecast_model.py         # Main analysis, modeling, evaluation & forecasting pipeline
├── historical_sales.csv      # Generated historical raw data
├── predictions.csv           # Out-of-sample 12-month future predictions (2026)
├── summary_statistics.csv    # Descriptive summary statistics of input variables
├── project_report.md         # Professional project report and business recommendations
│
└── plots/                    # Output visual assets
    ├── trend_analysis.png
    ├── correlation_heatmap.png
    ├── actual_vs_predicted.png
    ├── future_forecast.png
    └── feature_importance.png
```

---

## Getting Started

### 1. Prerequisites
Ensure you have Python 3.8+ installed along with the required libraries:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels
```

### 2. Running the Pipeline
Run the data simulator to create the sales database:
```bash
python generate_data.py
```
This outputs `historical_sales.csv` with simulated seasonality, promotions, and artificial anomalies/missing values.

Run the main analytical pipeline:
```bash
python forecast_model.py
```
This script cleans the data, runs the exploratory plots, trains the models, validates them on 2025, fits ARIMA on the full series, generates the 12-month out-of-sample forecast for 2026, and exports all CSVs and PNG plots.

---

## Modeling Results Summary

The models were trained on 2021–2024 data and validated on the 12 months of 2025:

| Model Name | MAE | RMSE | R² Score | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **$58,018.56** | **$77,749.76** | **0.7231** | **33.45%** |
| **Gradient Boosting** | $43,173.97 | $84,046.90 | 0.6765 | 37.07% |
| **Random Forest** | $39,873.28 | $87,340.97 | 0.6506 | 38.17% |
| **ARIMA (1,1,1)** | $108,272.20 | $157,292.05 | -0.1332 | 68.58% |

* **Linear Regression** achieved the highest overall fit ($R^2 = 0.7231$), indicating a robust linear relationship when combined with lag and rolling features.
* **ARIMA(1,1,1)** was fitted to the entire 60-month historical series to output the 12-month out-of-sample forecast for 2026 (stored in `predictions.csv`), projecting an annual revenue growth rate of **+3.76%** for 2026.

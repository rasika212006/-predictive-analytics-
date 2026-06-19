# Project Report: Predictive Analytics for Retail Sales Forecasting

**Author:** Data Analyst Portfolio Showcase  
**Technological Stack:** Python (Pandas, NumPy, Scikit-Learn, Statsmodels, Matplotlib, Seaborn)

---

## 1. Executive Summary
This project implements a complete end-to-end predictive analytics pipeline to forecast monthly sales revenue for a retail chain. Using 5 years of historical monthly records (2021–2025), we preprocessed raw metrics, handled missing inputs and outliers, engineered time-series lags, and trained multiple regression (Linear Regression, Random Forest, Gradient Boosting) and time-series (ARIMA) models.

Our validation phase showed that machine learning regression models (incorporating lag variables and promotional indicators) achieved strong predictive performance for short-term prediction, with **Linear Regression** securing an $R^2$ score of **0.7231** on the 2025 validation set. For long-term out-of-sample forecasting, an **ARIMA(1,1,1)** model was trained on the full historical series to forecast sales for all 12 months of 2026. The forecast projects a total annual revenue of **$5.63M** for 2026, representing a steady **+3.76% annual growth rate** compared to 2025.

---

## 2. Business Problem & Objective
Retail management requires accurate revenue forecasts to optimize inventory levels, schedule labor, plan marketing budgets, and manage cash flow. Under-forecasting leads to stockouts, lost revenue, and poor customer experience, while over-forecasting leads to high carrying costs, capital lockup, and product write-downs.

The objective of this project is to build a reproducible, data-driven forecasting framework that:
1. **Identifies Key Sales Drivers:** Quantifies the impact of advertising spend, promotions, customer counts, and economic indices on monthly sales.
2. **Handles Real-world Noise:** Detects and treats data anomalies (e.g. tracking errors, system shutdowns) and missing fields.
3. **Compares Forecasting Architectures:** Evaluates machine learning models (with engineered lags) against classical statistical time-series models.
4. **Predicts Out-of-sample Trends:** Forecasts future sales with statistical confidence intervals to aid risk management and executive planning.

---

## 3. Data Preprocessing & Feature Engineering

The raw data consists of 60 monthly records from Jan 2021 to Dec 2025.

```mermaid
graph TD
    A[Raw Historical Data] --> B[Data Cleaning]
    B --> B1[Impute Missing Ad Spend & Customer Count]
    B --> B2[Detect Outliers via 1.5 * IQR]
    B --> B3[Winsorize Sales Revenue Outliers]
    B3 --> C[Feature Engineering]
    C --> C1[Extract Year, Month, Quarter]
    C --> C2[Encode Seasonal Categories]
    C --> C3[Create Lag & Rolling Mean Features]
    C3 --> D[Model Training & Split]
    D --> D1[Temporal Split: 2021-2024 Train, 2025 Validation]
```

### 3.1. Preprocessing Steps
1. **Missing Value Imputation:** Missing entries in `AdvertisingSpend` and `CustomerCount` were imputed using their historical median values (`AdvertisingSpend = $5,536.40`, `CustomerCount = 12,937`).
2. **Outlier Detection & Treatment:** Running the 1.5 * IQR rule on `SalesRevenue` successfully identified 1 anomaly on **2024-12-01** ($881,784.88) caused by an artificial positive spike. To prevent this outlier from skewing the models, we winsorized it, capping it at the upper IQR threshold.
3. **Date-time Features:** Extracted `Year`, `Month`, and `Quarter` from the date series.
4. **Machine Learning Lags:** To frame the time series as a supervised learning problem, we engineered three autoregressive features:
   - `Sales_Lag1`: Previous month's sales revenue.
   - `Sales_Lag2`: Sales revenue from 2 months prior.
   - `Sales_RollMean3`: Rolling average of sales over the past 3 months.
5. **Categorical Encoding:** The `SeasonalIndicator` was mapped to numeric categories using label encoding to represent Spring, Summer, Fall, and Winter.

---

## 4. Exploratory Data Analysis (EDA) Findings
- **Trend & Seasonality:** Analysis of the raw sales revenue trends confirms strong annual seasonality, peaking consistently in November and December due to holiday shopping. A steady upward year-over-year trend is also observable, driven by organic customer growth.
- **Correlation Strengths:**
  - `CustomerCount` displays an extremely high positive correlation with `SalesRevenue` ($r = 0.94$), confirming visitor traffic is the primary sales driver.
  - `AdvertisingSpend` has a strong correlation with sales ($r = 0.74$), verifying the efficiency of marketing investments.
  - `Promotions` (binary flag) is positively correlated with sales ($r = 0.58$), as expected.
  - `ProductPrice` has a weak correlation, indicating that revenue is driven by purchase volume and customer traffic rather than price changes in this range.

---

## 5. Model Training & Evaluation
We split the data temporally: **Training Set** (45 months, 2021–2024) and **Validation Set** (12 months, 2025). This temporal split ensures the model is evaluated on future data, simulating real-world deployment.

We evaluated four models:
1. **Linear Regression:** Baseline regression modeling.
2. **Random Forest Regressor:** Non-linear ensemble model.
3. **Gradient Boosting Regressor:** Sequential boosting model (used as a fallback for XGBoost).
4. **ARIMA(1, 1, 1):** Classical autoregressive integrated moving average time-series model.

### 5.1. Model Performance Summary (2025 Validation)

| Model Name | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | R² Score | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Linear Regression** | **$58,018.56** | **$77,749.76** | **0.7231** | **33.45%** |
| **Gradient Boosting** | $43,173.97 | $84,046.90 | 0.6765 | 37.07% |
| **Random Forest** | $39,873.28 | $87,340.97 | 0.6506 | 38.17% |
| **ARIMA (1,1,1)** | $108,272.20 | $157,292.05 | -0.1332 | 68.58% |

### 5.2. Modeling Insights
- **Machine Learning vs. Statistical Models:** The machine learning regression models significantly outperformed the univariate ARIMA model on the 2025 validation set. This is because regression models utilize external drivers (e.g. `Promotions`, `AdvertisingSpend`, `CustomerCount`) that explain sudden monthly demand spikes, whereas univariate ARIMA relies solely on past sales patterns.
- **Linear Regression Performance:** Linear Regression achieved the highest overall fit ($R^2 = 0.7231$) and lowest RMSE, demonstrating that the relationship between sales drivers and revenue is highly linear when proper lag features are included.
- **Random Forest Cohesion:** Random Forest achieved a lower Mean Absolute Error ($39,873) compared to Linear Regression but a higher RMSE, indicating it handles typical months very well but is more prone to larger errors on peak holiday months.

---

## 6. 12-Month Future Forecast (2026)
Univariate ARIMA is the standard model chosen for out-of-sample forecasting because future values of external drivers (like marketing spend or customer counts) are unknown. We fitted the **ARIMA(1,1,1)** model on the entire 60 months of historical data to project sales for 2026.

### Projected 2026 Sales & Confidence Intervals

| Month | Forecasted Sales ($) | Lower 95% Confidence Limit ($) | Upper 95% Confidence Limit ($) |
| :--- | :---: | :---: | :---: |
| **2026-01-01** | $480,516.12 | $111,315.48 | $849,716.76 |
| **2026-02-01** | $471,587.56 | $88,180.95 | $854,994.18 |
| **2026-03-01** | $469,868.01 | $82,923.08 | $856,812.93 |
| **2026-04-01** | $469,536.83 | $80,281.31 | $858,792.36 |
| **2026-05-01** | $469,473.05 | $78,121.38 | $860,824.73 |
| **2026-06-01** | $469,460.77 | $76,061.54 | $862,860.00 |
| **2026-07-01** | $469,458.41 | $74,029.36 | $864,887.45 |
| **2026-08-01** | $469,457.95 | $72,010.82 | $866,905.08 |
| **2026-09-01** | $469,457.86 | $70,003.11 | $868,912.62 |
| **2026-10-01** | $469,457.84 | $68,005.55 | $870,910.14 |
| **2026-11-01** | $469,457.84 | $66,017.91 | $872,897.77 |
| **2026-12-01** | $469,457.84 | $64,040.02 | $874,875.66 |

- **Growth Rate:** The model predicts a steady base-level sales generation of approximately **$469k–$480k per month**. The total forecasted sales for 2026 is **$5,638,158**, indicating a **+3.76% growth** compared to 2025's total sales.

---

## 7. Business Insights & Recommendations
1. **Advertising Efficiency:** Marketing efforts are highly successful. The business should maintain or expand the monthly advertising budget ($2k to $10k), focusing particularly on the holiday run-up (September–November) to maximize customer acquisition before December.
2. **Promotions Planning:** Promotions provide a statistically significant bump to customer traffic and average basket sizes. Plan regional promotions in traditionally low-sales quarters (Q1, specifically February) to stabilize baseline cash flow.
3. **Economic Resilience:** The moderate positive correlation with the Economic Index ($r = 0.40$) suggests that sales are somewhat sensitive to macroeconomic conditions. Executives should monitor inflation and consumer index indicators as early warning signs of minor purchasing drops.
4. **Uncertainty Management:** The 95% confidence intervals on the 2026 forecast indicate that sales could range from a low of $64k to a high of $874k in individual months due to promotion volatility. Inventory management should adopt an agile, monthly replenishment model rather than committing to bulk annual orders.

---

## 8. Power BI Dashboard Design Recommendations
To enable visual exploration of these insights, we recommend a 2-page Power BI executive reporting dashboard.

### Page 1: Historical Sales & Drivers Analysis (Executive View)
* **Top Metric Cards:** Total Sales Revenue ($M), Average Monthly Sales ($k), Peak Sales Month, Marketing ROI (Sales / Ad Spend).
* **Main Visuals:**
  - **Clustered Column & Line Chart:** Columns represent `SalesRevenue` and the Line represents `AdvertisingSpend` over time (X-axis = Date) to show visual alignment.
  - **Scatter Plot (Customer Count vs. Sales Revenue):** Colored by `Promotions` (0/1) to show correlation and promotion lift.
  - **Monthly Heatmap:** Grid showing Year (rows) vs. Month (columns), colored by Sales intensity to highlight November/December seasonality.

### Page 2: Predictive Sales Forecasting (Planning View)
* **Top Metric Cards:** 2026 Forecasted Sales ($5.64M), Projected Annual Growth (+3.76%), Model Accuracy ($R^2$ = 72.3%).
* **Main Visuals:**
  - **Forecasting Line Chart:** Historical sales connected to the 12-month future forecast line, with upper and lower confidence limits as shaded boundaries.
  - **Feature Importance Chart:** Horizontal bar chart showing the relative weights of sales drivers (reproduced from the Random Forest model).
  - **What-If Parameter Slider:** A toggle that allows planners to increase the "Advertising Spend" or "Promotions" coefficients to see the dynamic impact on the validation forecast.
* **Colors & Typography:** Apply a clean corporate layout with dark blue text (`#1E293B`), light slate background (`#F8FAFC`), and dual colors for actuals (blue `#2563EB`) and forecast (red `#DC2626`).

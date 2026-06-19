import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
import os
import warnings

# Suppress warnings for cleaner execution logs
warnings.filterwarnings("ignore")

# Try importing XGBoost, fallback to GradientBoosting if unavailable
try:
    import xgboost as xgb
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
    print("[INFO] XGBoost is available and will be used in model comparison.")
except ImportError:
    XGB_AVAILABLE = False
    print("[INFO] XGBoost is not installed. Falling back to Scikit-Learn GradientBoostingRegressor.")

# Set plotting style for professional look
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'font.family': 'sans-serif'
})

def calculate_mape(y_true, y_pred):
    """Calculates Mean Absolute Percentage Error (MAPE)"""
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

def run_predictive_analytics():
    base_dir = os.path.dirname(__file__) or '.'
    plots_dir = os.path.join(base_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    
    # --- Load Data ---
    dataset_path = os.path.join(base_dir, 'historical_sales.csv')
    if not os.path.exists(dataset_path):
        print("[INFO] historical_sales.csv not found. Running generate_data.py...")
        from generate_data import generate_historical_sales
        df = generate_historical_sales()
        df.to_csv(dataset_path, index=False)
    else:
        df = pd.read_csv(dataset_path)
        
    print(f"[STATUS] Data loaded. Rows: {len(df)}, Columns: {df.shape[1]}")
    
    # Save original summary stats
    summary_stats = df.describe(include='all')
    summary_stats.to_csv(os.path.join(base_dir, 'summary_statistics.csv'))
    print("[STATUS] Saved raw summary statistics to summary_statistics.csv")
    
    # --- Step 1: Data Cleaning & Preprocessing ---
    print("\n--- Step 1: Preprocessing & Cleaning ---")
    df_clean = df.copy()
    
    # 1. Handle Missing Values
    # Impute missing values with medians
    ad_spend_median = df_clean['AdvertisingSpend'].median()
    cust_count_median = df_clean['CustomerCount'].median()
    
    df_clean['AdvertisingSpend'] = df_clean['AdvertisingSpend'].fillna(ad_spend_median)
    df_clean['CustomerCount'] = df_clean['CustomerCount'].fillna(cust_count_median)
    print(f"  - Imputed missing values. AdvertisingSpend median: ${ad_spend_median:,.2f}, CustomerCount median: {cust_count_median:,.1f}")
    
    # 2. Outlier Detection & Treatment in SalesRevenue
    # Detect outliers using 1.5 * IQR rule
    q1 = df_clean['SalesRevenue'].quantile(0.25)
    q3 = df_clean['SalesRevenue'].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    
    outliers = df_clean[(df_clean['SalesRevenue'] < lower_bound) | (df_clean['SalesRevenue'] > upper_bound)]
    print(f"  - Outlier detection (IQR method): Found {len(outliers)} anomalies in SalesRevenue.")
    if len(outliers) > 0:
        print("    Outlier months identified:")
        print(outliers[['Date', 'SalesRevenue']])
        
    # Outlier treatment: Winsorize (clip) to lower and upper bounds of 1.5 * IQR to prevent model skew
    df_clean['SalesRevenue_Cleaned'] = np.clip(df_clean['SalesRevenue'], lower_bound, upper_bound)
    print("  - SalesRevenue winsorized to IQR bounds for modeling.")
    
    # 3. Date-time Feature Extraction
    df_clean['Date'] = pd.to_datetime(df_clean['Date'])
    df_clean['Year'] = df_clean['Date'].dt.year
    df_clean['Month'] = df_clean['Date'].dt.month
    df_clean['Quarter'] = df_clean['Date'].dt.quarter
    
    # 4. Feature Engineering
    # Encode categorical variables: SeasonalIndicator
    le = LabelEncoder()
    df_clean['Season_Encoded'] = le.fit_transform(df_clean['SeasonalIndicator'])
    # Mapping details: Winter, Spring, Summer, Fall
    
    # Create Lag features and rolling statistics for Machine Learning regression models
    # Note: Shift(1) means lag of 1 month, Shift(2) means lag of 2 months
    df_clean['Sales_Lag1'] = df_clean['SalesRevenue_Cleaned'].shift(1)
    df_clean['Sales_Lag2'] = df_clean['SalesRevenue_Cleaned'].shift(2)
    df_clean['Sales_RollMean3'] = df_clean['SalesRevenue_Cleaned'].shift(1).rolling(window=3).mean()
    
    # Drop rows containing NaNs created by Lags (first 3 rows)
    df_clean_ml = df_clean.dropna().reset_index(drop=True)
    print(f"  - Feature engineering complete. Extracted lag, rolling mean, and date features. ML rows: {len(df_clean_ml)}")

    # --- Step 2: Exploratory Data Analysis (EDA) ---
    print("\n--- Step 2: Exploratory Data Analysis (EDA) ---")
    
    # Plot 1: Trend & Seasonality Analysis
    plt.figure(figsize=(12, 6))
    plt.plot(df_clean['Date'], df_clean['SalesRevenue'], marker='o', linestyle='-', color='#D62728', alpha=0.5, label='Raw Sales (with Outliers)')
    plt.plot(df_clean['Date'], df_clean['SalesRevenue_Cleaned'], marker='s', linestyle='-', color='#1F77B4', linewidth=2.5, label='Cleaned Sales')
    
    # Add shading for different years
    for y in df_clean['Year'].unique():
        year_data = df_clean[df_clean['Year'] == y]
        plt.axvspan(year_data['Date'].min(), year_data['Date'].max(), alpha=0.08, color=np.random.choice(['blue', 'grey', 'yellow', 'green']))
        
    plt.title('Monthly Sales Revenue Trend (2021 - 2025)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Date', fontweight='bold')
    plt.ylabel('Sales Revenue ($)', fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'trend_analysis.png'), dpi=300)
    plt.close()
    
    # Plot 2: Correlation Heatmap
    plt.figure(figsize=(10, 8))
    numeric_cols = ['SalesRevenue_Cleaned', 'AdvertisingSpend', 'CustomerCount', 'ProductPrice', 'Promotions', 'EconomicIndex', 'Year', 'Month']
    corr_matrix = df_clean_ml[numeric_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5, cbar_kws={'shrink': .8})
    plt.title('Correlation Matrix of Sales Drivers', fontsize=15, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'correlation_heatmap.png'), dpi=300)
    plt.close()
    print("  - Generated trend analysis and correlation plots.")
    
    # --- Step 3 & 4: Predictive Modeling & Evaluation ---
    print("\n--- Step 3 & 4: Predictive Modeling & Evaluation ---")
    
    # Features & Target for Machine Learning Models
    ml_features = ['AdvertisingSpend', 'CustomerCount', 'ProductPrice', 'Promotions', 
                   'EconomicIndex', 'Year', 'Month', 'Quarter', 'Season_Encoded', 
                   'Sales_Lag1', 'Sales_Lag2', 'Sales_RollMean3']
    
    X = df_clean_ml[ml_features]
    y = df_clean_ml['SalesRevenue_Cleaned']
    
    # Temporal Train-Validation Split: 
    # Train on 2021-01-01 to 2024-12-01, Validate on 2025-01-01 to 2025-12-01 (12 months validation)
    # This prevents temporal data leakage compared to random train_test_split.
    split_date = pd.to_datetime('2025-01-01')
    
    train_idx = df_clean_ml[df_clean_ml['Date'] < split_date].index
    val_idx = df_clean_ml[df_clean_ml['Date'] >= split_date].index
    
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx], y.loc[val_idx]
    val_dates = df_clean_ml.loc[val_idx, 'Date']
    
    print(f"  - Train split size: {len(X_train)} months (2021 - 2024)")
    print(f"  - Validation split size: {len(X_val)} months (2025)")
    
    # 1. Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_val)
    
    # 2. Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_val)
    
    # 3. XGBoost or Scikit-Learn GradientBoosting
    if XGB_AVAILABLE:
        model_xgb = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
        model_xgb.fit(X_train, y_train)
        ml_boost_pred = model_xgb.predict(X_val)
        boost_name = 'XGBoost Regressor'
        boost_model = model_xgb
    else:
        model_gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
        model_gb.fit(X_train, y_train)
        ml_boost_pred = model_gb.predict(X_val)
        boost_name = 'Gradient Boosting'
        boost_model = model_gb
        
    # 4. Time Series Model: ARIMA
    # For ARIMA, we use univariate modeling on the cleaned SalesRevenue series.
    # Training data for ARIMA (first 48 months)
    sales_series = df_clean.set_index('Date')['SalesRevenue_Cleaned']
    ts_train = sales_series[sales_series.index < split_date]
    ts_val = sales_series[sales_series.index >= split_date]
    
    # Fit ARIMA model (using p=1, d=1, q=1 as a standard robust baseline for seasonal trends)
    # We will fit ARIMA(1, 1, 1) and make it predict 12 steps ahead
    arima_model = ARIMA(ts_train, order=(1, 1, 1))
    arima_result = arima_model.fit()
    arima_pred = arima_result.forecast(steps=12).values
    
    # Evaluate Models
    models_dict = {
        'Linear Regression': lr_pred,
        'Random Forest': rf_pred,
        boost_name: ml_boost_pred,
        'ARIMA (1,1,1)': arima_pred
    }
    
    metrics_list = []
    for name, pred in models_dict.items():
        mae = mean_absolute_error(y_val, pred)
        mse = mean_squared_error(y_val, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_val, pred)
        mape = calculate_mape(y_val, pred)
        
        metrics_list.append({
            'Model': name,
            'MAE': round(mae, 2),
            'MSE': round(mse, 2),
            'RMSE': round(rmse, 2),
            'R2 Score': round(r2, 4),
            'MAPE (%)': round(mape, 2)
        })
        
    metrics_df = pd.DataFrame(metrics_list)
    print("\nModel Validation Comparison (2025 validation set):")
    print(metrics_df.to_string(index=False))
    
    # Save Metrics Comparison to project folder
    metrics_df.to_csv(os.path.join(base_dir, 'model_comparison_metrics.csv'), index=False)
    
    # Plot 3: Actual vs Predicted Validation Comparison
    plt.figure(figsize=(12, 6))
    plt.plot(val_dates, y_val, marker='o', label='Actual Sales (2025)', color='black', linewidth=2.5)
    plt.plot(val_dates, lr_pred, marker='s', linestyle='--', label='Linear Regression')
    plt.plot(val_dates, rf_pred, marker='^', linestyle='--', label='Random Forest')
    plt.plot(val_dates, ml_boost_pred, marker='x', linestyle='--', label=boost_name)
    plt.plot(val_dates, arima_pred, marker='d', linestyle='--', label='ARIMA (1,1,1)')
    
    plt.title('Validation Comparison: Actual vs Predicted Sales (2025)', fontsize=15, fontweight='bold', pad=15)
    plt.xlabel('Date', fontweight='bold')
    plt.ylabel('Sales Revenue ($)', fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'actual_vs_predicted.png'), dpi=300)
    plt.close()
    
    # Plot 4: Feature Importance (From Random Forest model)
    plt.figure(figsize=(10, 6))
    importances = rf.feature_importances_
    forest_importances = pd.Series(importances, index=ml_features).sort_values(ascending=False)
    
    sns.barplot(x=forest_importances.values, y=forest_importances.index, palette='viridis')
    plt.title('Random Forest Feature Importances for Sales Driver Estimation', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Relative Importance', fontweight='bold')
    plt.ylabel('Features', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # --- Step 5: Forecast Future Trends (2026 - next 12 months) ---
    print("\n--- Step 5: Forecasting 2026 Trends (ARIMA) ---")
    
    # Fit ARIMA model on the ENTIRE 5 years of historical data (60 months) to get the most accurate out-of-sample forecast
    full_arima_model = ARIMA(sales_series, order=(1, 1, 1))
    full_arima_result = full_arima_model.fit()
    
    # Forecast next 12 steps (months of 2026)
    forecast_steps = 12
    forecast_result = full_arima_result.get_forecast(steps=forecast_steps)
    forecast_mean = forecast_result.predicted_mean
    forecast_ci = forecast_result.conf_int()
    
    # Generate future dates
    future_dates = pd.date_range(start="2026-01-01", periods=forecast_steps, freq='MS')
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'Date': future_dates.strftime('%Y-%m-%d'),
        'ForecastedSales': forecast_mean.values.round(2),
        'Lower_CI': forecast_ci.iloc[:, 0].values.round(2),
        'Upper_CI': forecast_ci.iloc[:, 1].values.round(2)
    })
    
    predictions_df.to_csv(os.path.join(base_dir, 'predictions.csv'), index=False)
    print(f"  - Saved 12-month predictions (2026) to predictions.csv")
    print(predictions_df)
    
    # Calculate forecasted Growth Rate
    sales_2025_total = df_clean[df_clean['Year'] == 2025]['SalesRevenue_Cleaned'].sum()
    sales_2026_forecast = predictions_df['ForecastedSales'].sum()
    growth_rate = ((sales_2026_forecast - sales_2025_total) / sales_2025_total) * 100
    print(f"  - Projected Annual Revenue Growth (2025 vs. 2026): {growth_rate:+.2f}%")
    
    # Plot 5: Historical Trend + 12-Month Future Forecast with Confidence Interval
    plt.figure(figsize=(14, 7))
    # Historical Cleaned Sales
    plt.plot(df_clean['Date'], df_clean['SalesRevenue_Cleaned'], marker='o', label='Historical Sales (Cleaned)', color='#1F77B4', linewidth=2)
    
    # Forecasted Sales
    plt.plot(future_dates, forecast_mean, marker='s', label='ARIMA Forecast (2026)', color='#D62728', linewidth=2.5, linestyle='--')
    
    # Confidence Interval Shading
    plt.fill_between(future_dates, forecast_ci.iloc[:, 0], forecast_ci.iloc[:, 1], color='#FF9896', alpha=0.4, label='95% Confidence Interval')
    
    # Formatting
    plt.title('Historical Sales and 12-Month Out-of-Sample Sales Forecast (2026)', fontsize=16, fontweight='bold', pad=15)
    plt.xlabel('Date', fontweight='bold')
    plt.ylabel('Sales Revenue ($)', fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'future_forecast.png'), dpi=300)
    plt.close()
    
    print("\n[SUCCESS] All predictive analytics pipelines executed successfully.")
    print(f"  - Metrics: comparison spreadsheet saved.")
    print(f"  - Future forecasts: saved to predictions.csv.")
    print(f"  - Visualizations: 5 charts successfully generated in plots/ folder.")

if __name__ == '__main__':
    run_predictive_analytics()

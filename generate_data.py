import pandas as pd
import numpy as np
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_historical_sales(start_date="2021-01-01", end_date="2025-12-01"):
    """
    Generates a realistic historical dataset for retail sales forecasting.
    Includes seasonal trends, advertising effects, promotions, macroeconomic cycles,
    along with injected missing values and outliers for cleaning practice.
    """
    date_range = pd.date_range(start=start_date, end=end_date, freq='MS')
    n_months = len(date_range)
    
    # 1. Base Variables
    # Date-related seasonality
    months = date_range.month
    years = date_range.year - date_range.year.min()
    
    # Economic Index: Starts at 100, follows a slow random walk with a slight upward trend
    economic_index = 100.0 + np.cumsum(np.random.normal(0.2, 0.5, n_months))
    economic_index = np.clip(economic_index, 90.0, 115.0)
    
    # Advertising Spend: Fluctuates between $2,000 and $10,000, slightly rising over time
    advertising_spend = np.random.uniform(2000, 8000, n_months) + (years * 400)
    
    # Product Price: Relatively stable around $50
    product_price = np.random.normal(50.0, 2.0, n_months)
    
    # Promotions: Binary flag (0 or 1), 20% probability
    promotions = np.random.choice([0, 1], size=n_months, p=[0.8, 0.2])
    
    # Seasonal Indicator (Winter, Spring, Summer, Fall)
    seasonal_indicators = []
    for m in months:
        if m in [12, 1, 2]:
            seasonal_indicators.append('Winter')
        elif m in [3, 4, 5]:
            seasonal_indicators.append('Spring')
        elif m in [6, 7, 8]:
            seasonal_indicators.append('Summer')
        else:
            seasonal_indicators.append('Fall')
            
    # Seasonality Factor (Multiplier on Sales)
    # Winter (Holiday season Dec/Jan) has high demand, Summer has moderate, Spring/Fall standard
    season_multipliers = {
        12: 1.5,   # December peak
        11: 1.3,   # November pre-holiday
        1: 0.9,    # January drop
        2: 0.8,    # February low
        3: 1.0,    # Spring start
        4: 1.05,
        5: 1.1,
        6: 1.15,   # Summer peak
        7: 1.1,
        8: 1.05,
        9: 1.0,    # Fall start
        10: 1.05
    }
    
    # Calculate Customer Count
    # Influenced by Advertising, Promotions, Seasonality, and Economic index
    base_customers = 8000 + (years * 1000)
    ad_customer_boost = (advertising_spend / 100.0) * 12
    promo_customer_boost = promotions * 3500
    season_customer_mult = np.array([season_multipliers[m] for m in months])
    econ_customer_mult = economic_index / 100.0
    
    customer_count = (base_customers + ad_customer_boost + promo_customer_boost) * season_customer_mult * econ_customer_mult
    # Add random noise
    customer_count += np.random.normal(0, 500, n_months)
    customer_count = np.clip(customer_count, 3000, 30000).astype(int)
    
    # Calculate Sales Revenue
    # Primary driver is Customer Count, modified by product price, promotions, and economic index
    # Sales = CustomerCount * Average Basket Value * Conversion Rate
    # Basket value / Conversion is boosted by promotions
    conversion_rate = 0.25 + (promotions * 0.05) # 25% standard conversion, 30% with promo
    avg_items_per_customer = 2.2 + (promotions * 0.4)
    
    base_sales = customer_count * conversion_rate * avg_items_per_customer * product_price
    # Add noise (approx 5% standard deviation)
    noise = np.random.normal(0, base_sales * 0.04)
    sales_revenue = (base_sales + noise).round(2)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': date_range.strftime('%Y-%m-%d'),
        'SalesRevenue': sales_revenue,
        'AdvertisingSpend': advertising_spend.round(2),
        'CustomerCount': customer_count,
        'ProductPrice': product_price.round(2),
        'SeasonalIndicator': seasonal_indicators,
        'Promotions': promotions,
        'EconomicIndex': economic_index.round(2)
    })
    
    # 2. Inject Missing Values
    # We will inject NaN values in AdvertisingSpend and CustomerCount (demonstrating cleaning step)
    missing_ad_idx = [10, 25, 45] # Specific month indices
    missing_cust_idx = [5, 38]
    
    df.loc[missing_ad_idx, 'AdvertisingSpend'] = np.nan
    df.loc[missing_cust_idx, 'CustomerCount'] = np.nan
    
    # 3. Inject Outliers / Anomalies
    # Specific months with massive spikes/dips to demonstrate outlier cleaning
    # Month 15: Huge artificial positive spike in sales revenue (Viral campaign)
    df.loc[15, 'SalesRevenue'] = (df.loc[15, 'SalesRevenue'] * 2.5).round(2)
    
    # Month 50: Severe artificial negative drop in sales revenue (System crash)
    df.loc[50, 'SalesRevenue'] = (df.loc[50, 'SalesRevenue'] * 0.2).round(2)
    
    return df

if __name__ == '__main__':
    # Ensure workspace directory exists
    os.makedirs(os.path.dirname(__file__) or '.', exist_ok=True)
    
    print("Generating synthetic historical sales dataset...")
    df = generate_historical_sales()
    
    dataset_path = os.path.join(os.path.dirname(__file__) or '.', 'historical_sales.csv')
    df.to_csv(dataset_path, index=False)
    print(f"Dataset successfully created and saved to {dataset_path}!")
    print(f"Shape: {df.shape}")
    print(df.head())
    print("\nMissing values summary:")
    print(df.isnull().sum())

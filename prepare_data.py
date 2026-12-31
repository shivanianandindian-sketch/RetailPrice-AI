
import pandas as pd
import numpy as np

print("=" * 50)
print("RETAILPRICE AI - DATA PREPARATION")
print("=" * 50)

# 1. Load datasets
print("\nLoading datasets...")

sales = pd.read_csv("data/raw/sales_train_validation.csv")
calendar = pd.read_csv("data/raw/calendar.csv")
prices = pd.read_csv("data/raw/sell_prices.csv")

# 2. Select a manageable sample of product-store combinations
# We use 1,000 series for initial model development.
sales = sales.sample(
    n=min(1000, len(sales)),
    random_state=42
)

print("Selected product-store combinations:", len(sales))

# 3. Select the last 365 days of sales
sales_days = sales.columns[6:]
selected_days = sales_days[-365:]

# 4. Convert wide sales data into long format
print("\nConverting sales data...")

sales_long = sales.melt(
    id_vars=[
        "id", "item_id", "dept_id",
        "cat_id", "store_id", "state_id"
    ],
    value_vars=selected_days,
    var_name="d",
    value_name="demand"
)

# 5. Merge calendar information
print("Merging calendar data...")

calendar_features = calendar[
    [
        "d", "date", "wm_yr_wk",
        "weekday", "wday", "month", "year",
        "event_name_1", "event_type_1",
        "snap_CA", "snap_TX", "snap_WI"
    ]
]

data = sales_long.merge(
    calendar_features,
    on="d",
    how="left"
)

# 6. Merge selling prices
print("Merging price data...")

data = data.merge(
    prices,
    on=["store_id", "item_id", "wm_yr_wk"],
    how="left"
)

# 7. Handle missing calendar event values
data["event_name_1"] = data["event_name_1"].fillna("None")
data["event_type_1"] = data["event_type_1"].fillna("None")

# 8. Create date-based features
data["date"] = pd.to_datetime(data["date"])

data["day"] = data["date"].dt.day
data["day_of_week"] = data["date"].dt.day_of_week
data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)

# 9. Sort before creating lag features
data = data.sort_values(["id", "date"]).reset_index(drop=True)

# 10. Create historical demand features
print("Creating lag and rolling features...")

grouped = data.groupby("id")["demand"]

data["lag_7"] = grouped.shift(7)
data["lag_28"] = grouped.shift(28)

data["rolling_mean_7"] = (
    data.groupby("id")["demand"]
    .transform(lambda x: x.shift(1).rolling(7).mean())
)

data["rolling_mean_28"] = (
    data.groupby("id")["demand"]
    .transform(lambda x: x.shift(1).rolling(28).mean())
)

# 11. Remove rows without required history or prices
data = data.dropna(
    subset=[
        "sell_price",
        "lag_7",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_28"
    ]
)

# 12. Save processed dataset
output_path = "data/processed/retail_data.csv"

data.to_csv(output_path, index=False)

# 13. Display results
print("\nProcessed Dataset Shape:", data.shape)
print("\nDataset Columns:")
print(data.columns.tolist())

print("\nSample Data:")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nSaved successfully to:", output_path)
print("\nDATA PREPARATION COMPLETED!")


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Project introduction
print("=" * 50)
print("RETAILPRICE AI - DATASET ANALYSIS")
print("=" * 50)

# Load the three Walmart datasets
calendar = pd.read_csv("data/raw/calendar.csv")
sales = pd.read_csv("data/raw/sales_train_validation.csv")
prices = pd.read_csv("data/raw/sell_prices.csv")

# Display dataset dimensions
print("\nDataset Shapes:")
print("Calendar:", calendar.shape)
print("Sales:", sales.shape)
print("Prices:", prices.shape)

# Display sample records
print("\nCalendar Sample:")
print(calendar.head())

print("\nSales Sample:")
print(sales.iloc[:5, :8])

print("\nPrices Sample:")
print(prices.head())

# ==========================================
# DATA QUALITY ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("DATA QUALITY ANALYSIS")
print("=" * 50)

# 1. Missing values
print("\nMissing Values:")

print("\nCalendar:")
print(calendar.isnull().sum())

print("\nSales total missing values:")
print(sales.isnull().sum().sum())

print("\nPrices:")
print(prices.isnull().sum())

# 2. Duplicate records
print("\nDuplicate Records:")

print("Calendar:", calendar.duplicated().sum())
print("Sales:", sales.duplicated().sum())
print("Prices:", prices.duplicated().sum())

# 3. Data types
print("\nSales Data Types:")
print(sales.dtypes.value_counts())

print("\nPrices Data Types:")
print(prices.dtypes)

# ==========================================
# BASIC STATISTICAL ANALYSIS
# ==========================================

print("\n" + "=" * 50)
print("STATISTICAL ANALYSIS")
print("=" * 50)

# Daily sales columns start after 6 metadata columns
sales_days = sales.columns[6:]

print("\nTotal Units Sold:", sales[sales_days].sum().sum())

print("\nAverage Daily Sales Per Product-Store:")
print(sales[sales_days].mean().mean())

print("\nPrice Statistics:")
print(prices["sell_price"].describe())

# ==========================================
# DATASET MEMORY USAGE
# ==========================================

print("\nMemory Usage:")

print("Calendar:", calendar.memory_usage(deep=True).sum() / 1024**2, "MB")
print("Sales:", sales.memory_usage(deep=True).sum() / 1024**2, "MB")
print("Prices:", prices.memory_usage(deep=True).sum() / 1024**2, "MB")


# ==========================================
# SALES ANALYSIS BY CATEGORY AND STORE
# ==========================================

print("\n" + "=" * 50)
print("SALES BY CATEGORY")
print("=" * 50)

# Calculate total sales for each product
sales["total_sales"] = sales[sales_days].sum(axis=1)

# Category-wise sales
category_sales = sales.groupby("cat_id")["total_sales"].sum()

print("\nTotal Sales by Category:")
print(category_sales.sort_values(ascending=False))

# Store-wise sales
print("\n" + "=" * 50)
print("SALES BY STORE")
print("=" * 50)

store_sales = sales.groupby("store_id")["total_sales"].sum()

print("\nTotal Sales by Store:")
print(store_sales.sort_values(ascending=False))

# Department-wise sales
print("\n" + "=" * 50)
print("SALES BY DEPARTMENT")
print("=" * 50)

department_sales = sales.groupby("dept_id")["total_sales"].sum()

print("\nTotal Sales by Department:")
print(department_sales.sort_values(ascending=False))

# ==========================================
# VISUALIZATION
# ==========================================

plt.figure(figsize=(8, 5))

category_sales.sort_values().plot(
    kind="barh",
    title="Total Sales by Product Category"
)

plt.xlabel("Total Units Sold")
plt.ylabel("Category")
plt.tight_layout()
plt.savefig("category_sales.png")
plt.show()

plt.figure(figsize=(9, 5))

store_sales.sort_values().plot(
    kind="bar",
    title="Total Sales by Store"
)

plt.xlabel("Store")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("store_sales.png")
plt.show()


# ==========================================
# DAILY SALES TREND
# ==========================================

print("\n" + "=" * 50)
print("DAILY SALES TREND")
print("=" * 50)

# Calculate total units sold each day
daily_sales = sales[sales_days].sum(axis=0)

# Connect daily sales with actual calendar dates
daily_sales_df = pd.DataFrame({
    "d": daily_sales.index,
    "total_sales": daily_sales.values
})

daily_sales_df = daily_sales_df.merge(
    calendar[["d", "date"]],
    on="d",
    how="left"
)

daily_sales_df["date"] = pd.to_datetime(daily_sales_df["date"])

print("\nDaily Sales Summary:")
print(daily_sales_df["total_sales"].describe())

# Plot daily sales
plt.figure(figsize=(14, 5))

plt.plot(
    daily_sales_df["date"],
    daily_sales_df["total_sales"]
)

plt.title("Walmart Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Units Sold")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("daily_sales_trend.png")
plt.show()
# ==========================================
# SAVE EDA RESULTS
# ==========================================

daily_sales_df.to_csv(
    "reports/daily_sales_summary.csv",
    index=False
)

category_sales.to_csv(
    "reports/category_sales.csv"
)

store_sales.to_csv(
    "reports/store_sales.csv"
)

department_sales.to_csv(
    "reports/department_sales.csv"
)

print("\nEDA results saved successfully!")

#-----------------------------------------------
# SCREENSHOT UPDATE
#------------------------------------------------
plt.savefig("screenshots/category_sales.png")
plt.savefig("screenshots/store_sales.png")
plt.savefig("screenshots/daily_sales_trend.png")
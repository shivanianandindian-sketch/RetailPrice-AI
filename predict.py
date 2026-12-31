import pandas as pd
import joblib

# Load trained model and processed data
model = joblib.load("models/tuned_model.joblib")
data = pd.read_csv("data/processed/retail_data.csv")

def predict_demand(item_id, store_id, forecast_date, selling_price, cost_price):
    item_id = item_id.strip()
    store_id = store_id.strip()
    forecast_date = pd.to_datetime(forecast_date)
    if selling_price <= 0:
        raise ValueError("Selling price must be greater than zero.")

    if cost_price < 0:
        raise ValueError("Cost price cannot be negative.")

    # Get historical records for the selected product and store
    history = data[
        (data["item_id"] == item_id) &
        (data["store_id"] == store_id)
    ].copy()

    history["date"] = pd.to_datetime(history["date"])

    # Keep records before the forecast date
    history = history[history["date"] < forecast_date]
    history = history.sort_values("date")
    if history.empty:
        raise ValueError("No historical data found for this item and store.")

    if len(history) < 28:
        raise ValueError(
            f"Only {len(history)} historical records found. "
            "At least 28 are required."
        )

    # Calculate historical demand features
    demand = history["demand"]

    lag_7 = demand.iloc[-7]
    lag_28 = demand.iloc[-28]
    rolling_mean_7 = demand.tail(7).mean()
    rolling_mean_28 = demand.tail(28).mean()

    # Use the latest available product information
    latest = history.iloc[-1]

    # Prepare model input
    input_data = pd.DataFrame([{
        "item_id": item_id,
        "dept_id": latest["dept_id"],
        "cat_id": latest["cat_id"],
        "store_id": store_id,
        "month": forecast_date.month,
        "day_of_week": forecast_date.day_of_week,
        "sell_price": selling_price,
        "lag_7": lag_7,
        "lag_28": lag_28,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_28": rolling_mean_28,
        "snap_CA": latest["snap_CA"],
        "snap_TX": latest["snap_TX"],
        "snap_WI": latest["snap_WI"]
    }])

    # Predict demand
    predicted_demand = max(0, float(model.predict(input_data)[0]))

    # Calculate business metrics
    revenue = selling_price * predicted_demand
    estimated_profit = (selling_price - cost_price) * predicted_demand

    return {
        "predicted_demand": round(predicted_demand, 2),
        "revenue": round(revenue, 2),
        "estimated_profit": round(estimated_profit, 2)
    }


if __name__ == "__main__":

    print("RetailPrice AI - Demand Prediction")

    item_id = input("Enter Item ID: ")
    store_id = input("Enter Store ID: ")
    forecast_date = input("Enter Date (YYYY-MM-DD): ")
    selling_price = float(input("Enter Selling Price: "))
    cost_price = float(input("Enter Cost Price: "))

    try:
        result = predict_demand(
            item_id,
            store_id,
            forecast_date,
            selling_price,
            cost_price
        )

        print("\nPrediction Results")
        print("------------------")
        print("Predicted Demand:", result["predicted_demand"])
        print("Estimated Revenue:", result["revenue"])
        print("Estimated Profit:", result["estimated_profit"])

    except ValueError as error:
        print("Error:", error) 
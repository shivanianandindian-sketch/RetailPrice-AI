
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 50)
print("RETAILPRICE AI - MODEL TRAINING")
print("=" * 50)

# 1. Load processed dataset
data = pd.read_csv("data/processed/retail_data.csv")

data["date"] = pd.to_datetime(data["date"])

# 2. Select features and target
features = [
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "month",
    "day_of_week",
    "sell_price",
    "lag_7",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "snap_CA",
    "snap_TX",
    "snap_WI"
]

target = "demand"

X = data[features]
y = data[target]

# 3. Chronological train-test split
split_date = data["date"].quantile(0.8)

train_mask = data["date"] < split_date

X_train = X[train_mask]
X_test = X[~train_mask]

y_train = y[train_mask]
y_test = y[~train_mask]

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))
print("Split date:", split_date)

# 4. Preprocess categorical and numerical features
categorical_features = [
    "item_id", "dept_id", "cat_id", "store_id"
]

numerical_features = [
    "month", "day_of_week", "sell_price",
    "lag_7", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "snap_CA", "snap_TX", "snap_WI"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        )
    ]
)

# 5. Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}

# 6. Train and evaluate models
results = []
best_model = None
best_name = None
best_mae = float("inf")

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

for name, model in models.items():

    print(f"\nTraining {name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_name = name

# 7. Save model comparison
results_df = pd.DataFrame(results)

print("\n" + "=" * 50)
print("MODEL COMPARISON")
print("=" * 50)

print(results_df)

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

# 8. Save best model
joblib.dump(
    best_model,
    "models/best_model.joblib"
)

print("\nBest Model:", best_name)
print("Best MAE:", round(best_mae, 4))
print("Model saved to models/best_model.joblib")

print("\nMODEL TRAINING COMPLETED!")

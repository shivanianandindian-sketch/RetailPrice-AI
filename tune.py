
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 50)
print("RETAILPRICE AI - HYPERPARAMETER TUNING")
print("=" * 50)

# 1. Load processed dataset
data = pd.read_csv("data/processed/retail_data.csv")

data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date")

# 2. Features and target
features = [
    "item_id", "dept_id", "cat_id", "store_id",
    "month", "day_of_week", "sell_price",
    "lag_7", "lag_28",
    "rolling_mean_7", "rolling_mean_28",
    "snap_CA", "snap_TX", "snap_WI"
]

X = data[features]
y = data["demand"]

# 3. Chronological train-validation split
split_date = data["date"].quantile(0.8)

train_mask = data["date"] < split_date

X_train = X[train_mask]
X_val = X[~train_mask]

y_train = y[train_mask]
y_val = y[~train_mask]

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))

# 4. Preprocessing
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

# 5. Test different hyperparameter combinations
parameter_sets = [
    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "max_features": 1.0
    },
    {
        "n_estimators": 150,
        "max_depth": 15,
        "min_samples_leaf": 5,
        "max_features": 1.0
    },
    {
        "n_estimators": 150,
        "max_depth": 20,
        "min_samples_leaf": 3,
        "max_features": 0.8
    }
]

results = []
best_mae = float("inf")
best_model = None
best_params = None

for i, params in enumerate(parameter_sets, start=1):

    print(f"\nTesting configuration {i}:")
    print(params)

    model = RandomForestRegressor(
        **params,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    r2 = r2_score(y_val, predictions)

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    results.append({
        "Configuration": i,
        **params,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    if mae < best_mae:
        best_mae = mae
        best_model = pipeline
        best_params = params

# 6. Save tuning results
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/tuning_results.csv",
    index=False
)

# 7. Save best tuned model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/tuned_model.joblib"
)

print("\n" + "=" * 50)
print("TUNING COMPLETED")
print("=" * 50)

print("\nBest Parameters:")
print(best_params)

print("\nBest Validation MAE:", round(best_mae, 4))
print("\nSaved: models/tuned_model.joblib")
print("Saved: reports/tuning_results.csv")

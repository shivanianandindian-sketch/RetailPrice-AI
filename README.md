# 🛒 RetailPrice AI
### Smart Retail Demand Forecasting & Pricing Decision Support

<p align="center">

  **Turning Retail Data into Smarter Business Decisions with Machine Learning.**

  <img src="https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange" />
  <img src="https://img.shields.io/badge/Framework-Flask-black?logo=flask" />
  <img src="https://img.shields.io/badge/Deployment-Docker-2496ED?logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />

</p>

---

## 🌟 Overview

**RetailPrice AI** is a machine learning-powered retail demand forecasting and pricing decision-support application.

It helps retailers understand expected product demand, estimate revenue, and calculate potential gross profit using historical sales, product information, store information, calendar features, and selling prices.

The application combines an end-to-end machine learning pipeline with a Flask web interface, allowing users to generate predictions through an interactive dashboard.

### 🎯 Project Goals

- 📈 Predict product demand using historical sales data.
- 💰 Estimate revenue and potential gross profit.
- 🏷️ Analyze selling prices alongside demand patterns.
- 🏪 Support product-store-level retail analysis.
- 🤖 Build and deploy an end-to-end machine learning application.

---

## 🖥️ Application Preview

<!-- Add your application screenshots here after deployment -->

## 🖥️ Application Preview

### Web Application

| Dashboard | Login Page |
|---|---|
| ![Dashboard](screenshots/dashboard.png) | ![Login](screenshots/login.png) |

| Demand Prediction | Prediction History |
|---|---|
| ![Prediction](screenshots/prediction.png) | ![History](screenshots/pred_his.png) |

### Exploratory Data Analysis

| Category Sales | Store Sales |
|---|---|
| ![Category Sales](screenshots/category_sales.png) | ![Store Sales](screenshots/store_sales.png) |

![Daily Sales Trend](screenshots/daily_sales_trend.png)

## 🏗️ System Architecture

The application follows an end-to-end machine learning architecture, from raw data processing to model serving.

flowchart TD
    A["Walmart M5 Dataset"] --> B["Data Cleaning and Preparation"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Feature Engineering"]
    D --> E["Model Training"]
    E --> F["Hyperparameter Tuning"]
    F --> G["Saved Random Forest Model"]
    G --> H["Prediction Module"]
    H --> I["Flask Web Application"]
    I --> J["Demand, Revenue and Profit Estimates"]

### 🔄 Machine Learning Workflow

```mermaid
flowchart TD
    A["Raw CSV Files"] --> B["Data Exploration"]
    B --> C["Data Preprocessing"]
    C --> D["Feature Engineering"]
    D --> E["Chronological Train-Validation Split"]
    E --> F["Linear Regression"]
    E --> G["Decision Tree"]
    E --> H["Random Forest"]
    F --> I["Model Evaluation"]
    G --> I
    H --> I
    I --> J["Hyperparameter Tuning"]
    J --> K["Best Model Selection"]
    K --> L["Model Serialization (.joblib)"]
    L --> M["Prediction & Evaluation"]
```

---

## 📊 Dataset

This project uses the **Walmart M5 Forecasting – Accuracy Dataset**.

🔗 **Dataset:** [Kaggle – M5 Forecasting Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)

The dataset contains historical Walmart product sales, calendar events, and weekly selling prices.

### Dataset Files

| File | Description |
|---|---|
| `calendar.csv` | Dates, events, and SNAP indicators |
| `sales_train_validation.csv` | Historical product-store sales |
| `sell_prices.csv` | Weekly selling prices |

### Dataset Highlights

- 🏪 10 Walmart stores across California, Texas, and Wisconsin.
- 📦 30,490 product-store time series.
- 📅 1,913 historical daily sales columns.
- 🛍️ Three product categories: Foods, Household, and Hobbies.

**Note:** Raw dataset files are not included in this repository. Download them from Kaggle and place them in `data/raw/`. Follow the dataset's applicable terms.

---

## ⚙️ Feature Engineering

The project transforms historical retail data into machine learning features.

| Feature | Description |
|---|---|
| `item_id` | Product identifier |
| `store_id` | Store identifier |
| `sell_price` | Product selling price |
| `month` | Month of the year |
| `day_of_week` | Day of the week |
| `lag_7` | Demand seven days earlier |
| `lag_28` | Demand 28 days earlier |
| `rolling_mean_7` | Previous seven-day average demand |
| `rolling_mean_28` | Previous 28-day average demand |
| SNAP indicators | SNAP program indicators |

Categorical features are encoded using One-Hot Encoding, while numerical features are processed using median imputation.

---

## 🤖 Machine Learning Models

Three regression algorithms were evaluated.

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### 📈 Model Performance

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 0.9382 | 1.7644 | 0.6144 |
| Decision Tree | 0.9450 | 1.8592 | 0.5719 |
| Random Forest | 0.9118 | 1.7005 | 0.6419 |
| **Tuned Random Forest** | **0.9113** | **1.6995** | **0.6395** |

<details>
<summary>🎯 Best Hyperparameter Configuration</summary>

```python
{
    "n_estimators": 150,
    "max_depth": 15,
    "min_samples_leaf": 5,
    "max_features": 1.0
}
```

**Selected metric:** Mean Absolute Error (MAE)

**Validation MAE:** 0.9113

</details>

The tuned Random Forest model was selected based on the lowest validation MAE.

---

## 💡 Application Features

| Feature | Description |
|---|---|
| 🔐 User Authentication | Register and log in securely |
| 🏪 Product-Store Selection | Select a product and store |
| 📈 Demand Prediction | Predict expected product demand |
| 💰 Revenue Estimation | Calculate expected revenue |
| 🧮 Gross Profit Estimation | Estimate gross profit using supplied cost price |
| 📜 Prediction History | View previous predictions for the logged-in user |
| 🐳 Docker Support | Run the application inside a container |

### 💰 Business Calculations

The application calculates:

**Revenue**

\[
Revenue = Selling\ Price \times Predicted\ Demand
\]

**Estimated Gross Profit**

\[
Gross\ Profit = (Selling\ Price-Cost\ Price)\times Predicted\ Demand
\]

These are scenario-based estimates, not guaranteed financial outcomes.

---

## 🗂️ Project Structure

```text
RetailPrice-AI/
│
├── 📁 data/
│   ├── raw/
│   └── processed/
│       └── retail_data.csv
│
├── 📁 models/
│   └── tuned_model.joblib
│
├── 📁 notebooks/
│   └── notebook.ipynb
│
├── 📁 reports/
│   ├── category_sales.csv
│   ├── daily_sales_summary.csv
│   ├── department_sales.csv
│   ├── model_comparison.csv
│   ├── store_sales.csv
│   └── tuning_results.csv
│
├── 📁 screenshots/
│   ├── category_sales.png
│   ├── store_sales.png
│   └── daily_sales_trend.png
│
├── 📁 static/
├── 📁 templates/
│
├── 🐍 eda.py
├── 🐍 prepare_data.py
├── 🐍 train.py
├── 🐍 tune.py
├── 🐍 predict.py
├── 🐍 app.py
│
├── 📄 requirements.txt
├── 🐳 Dockerfile
├── 📄 .dockerignore
└── 📄 .gitignore
```

---

## 🚀 Installation & Setup

### 1️⃣ Clone the Repository

```powershell
git clone https://github.com/shivanianandindian-sketch/RetailPrice-AI.git

cd RetailPrice-AI
```

### 2️⃣ Create a Virtual Environment

```powershell
py -3.14 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

### 3️⃣ Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4️⃣ Download the Dataset

Download the three required CSV files from Kaggle and place them inside:

```text
data/raw/
```

---

## 🧪 Run the Machine Learning Pipeline

Execute the scripts in the following order:

```powershell
python eda.py

python prepare_data.py

python train.py

python tune.py
```

| Script | Purpose |
|---|---|
| `eda.py` | Exploratory data analysis |
| `prepare_data.py` | Data cleaning and feature engineering |
| `train.py` | Train and evaluate baseline models |
| `tune.py` | Hyperparameter tuning and final model saving |
| `predict.py` | Load model and generate demand predictions |

---

## 🌐 Run the Flask Application

After the processed dataset and tuned model are available, start the application:

```powershell
python app.py
```

Open your browser:

👉 http://127.0.0.1:5000

Register an account, log in, select a product-store combination, enter the forecast date and pricing details, and generate a prediction.

---

## 🐳 Docker Deployment

Build the Docker image:

```powershell
docker build -t retailprice-ai .
```

Run the container:

```powershell
docker run -d -p 5000:5000 --name retailprice-container -e SECRET_KEY="your-secret-key" retailprice-ai
```

Access the application:

👉 http://localhost:5000

---

## ⚠️ Limitations

- The model is trained on Walmart historical data and may not generalize directly to all retailers.
- Historical observational prices do not establish causal effects of price changes.
- Cost price is entered by the user because it is not included in the dataset.
- Evaluation uses a chronological validation split with historical demand features. It does not represent a full multi-step future forecast.
- SQLite data persistence depends on deployment storage configuration.

---

## 🔮 Future Enhancements

- 📊 Advanced interactive analytics dashboard.
- 🏷️ Interactive price scenario comparison.
- 💹 Profit-oriented pricing recommendations.
- 🧠 Advanced time-series forecasting models.
- 🗄️ PostgreSQL database integration.
- 🏪 Support for additional retail datasets and businesses.

---

## 👩‍💻 Author

**Shivani Anand**

🔗 GitHub: [shivanianandindian-sketch](https://github.com/shivanianandindian-sketch)

📁 Project Repository: [RetailPrice-AI](https://github.com/shivanianandindian-sketch/RetailPrice-AI)

---

<p align="center">

  ### 🛒 RetailPrice AI

  **Smarter Forecasts. Better Pricing Decisions. Stronger Retail Insights.**

  *Built with Python, Machine Learning, Flask & Docker.*

</p>
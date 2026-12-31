
import os
import sqlite3
import pandas as pd
from functools import wraps

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash

from predict import predict_demand

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY",
    "development-key-change-before-deployment"
)

DATABASE = "retailprice.db"


# Database connection
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# Create database tables
def init_db():
    conn = get_db()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            item_id TEXT NOT NULL,
            store_id TEXT NOT NULL,
            forecast_date TEXT NOT NULL,
            selling_price REAL NOT NULL,
            cost_price REAL NOT NULL,
            predicted_demand REAL NOT NULL,
            revenue REAL NOT NULL,
            estimated_profit REAL NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


# Login protection
def login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return function(*args, **kwargs)

    return wrapper


# Registration
@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        if not username or len(password) < 8:
            flash("Enter a username and a password of at least 8 characters.")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        conn = get_db()

        try:
            conn.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, hashed_password)
            )
            conn.commit()
            flash("Account created! Please log in.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Username already exists.")

        finally:
            conn.close()

    return render_template("register.html")


# Login
@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,)
        ).fetchone()
        conn.close()

        if user and check_password_hash(user["password"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]

            return redirect(url_for("home"))

        flash("Invalid username or password.")

    return render_template("login.html")


# Logout
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# Main dashboard and prediction
@app.route("/", methods=["GET", "POST"])
@login_required
def home():

    result = None
    error = None
    data = pd.read_csv("data/processed/retail_data.csv")

    product_store_options = (
        data[["item_id", "store_id"]]
        .drop_duplicates()
        .sort_values(["item_id", "store_id"])
        .to_dict(orient="records")
    )

    if request.method == "POST":
        try:
            selected_pair = request.form.get("product_store", "")

            if not selected_pair or "|" not in selected_pair:
                raise ValueError("Please select a valid product and store.")

            item_id, store_id = selected_pair.split("|", 1)
            forecast_date = request.form["forecast_date"]
            selling_price = float(request.form["selling_price"])
            cost_price = float(request.form["cost_price"])

            if selling_price <= 0 or cost_price < 0:
                raise ValueError("Enter valid selling and cost prices.")

            result = predict_demand(
                item_id,
                store_id,
                forecast_date,
                selling_price,
                cost_price
            )

            # Save prediction under the logged-in user
            conn = get_db()

            conn.execute("""
                INSERT INTO prediction_history (
                    user_id, item_id, store_id, forecast_date,
                    selling_price, cost_price, predicted_demand,
                    revenue, estimated_profit
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session["user_id"],
                item_id,
                store_id,
                forecast_date,
                selling_price,
                cost_price,
                result["predicted_demand"],
                result["revenue"],
                result["estimated_profit"]
            ))

            conn.commit()
            conn.close()

        except (ValueError, KeyError) as e:
            error = str(e)

        except Exception:
            error = "Something went wrong. Please check your inputs."

    # Only show this user's history
    conn = get_db()

    history = conn.execute("""
        SELECT * FROM prediction_history
        WHERE user_id = ?
        ORDER BY created_at DESC
    """, (session["user_id"],)).fetchall()

    conn.close()

    return render_template(
        "index.html",
        result=result,
        error=error,
        history=history,
        username=session["username"],
        product_store_options=product_store_options
    )

init_db()
if __name__ == "__main__":
    app.run(debug=True)

"""
Housing Price Prediction System - Flask web application.

Trains Linear Regression and Random Forest models on data/Housing.csv at start-up,
selects the one with the higher R2 score on the hold-out set, and serves
predictions through a simple web interface (index.html).

Run:  python app.py   ->   http://127.0.0.1:5000
"""
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/Housing.csv"
TARGET = "price"
NUMERIC = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BINARY = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
CATEGORICAL = ["furnishingstatus"]
FURNISHING = ["furnished", "semi-furnished", "unfurnished"]

app = Flask(__name__)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and encode yes/no columns as 1/0."""
    df = df.drop_duplicates().copy()
    for col in NUMERIC:
        df[col] = df[col].fillna(df[col].median())
    df[CATEGORICAL[0]] = df[CATEGORICAL[0]].fillna(df[CATEGORICAL[0]].mode()[0])
    for col in BINARY:
        df[col] = df[col].map({"yes": 1, "no": 0}).fillna(0).astype(int)
    return df


def build_pipeline(model) -> Pipeline:
    """Scaling + one-hot encoding followed by the given regressor."""
    prep = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("prep", prep), ("model", model)])


def train():
    """Train both models, evaluate on the test split and return the best one."""
    df = clean(pd.read_csv(DATA_PATH))
    X, y = df[NUMERIC + BINARY + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    }
    results, best = {}, None
    for name, estimator in candidates.items():
        pipe = build_pipeline(estimator).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "mae": float(mean_absolute_error(y_test, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "r2": float(r2_score(y_test, pred)),
        }
        print(f"{name:18s} MAE={results[name]['mae']:,.0f}  RMSE={results[name]['rmse']:,.0f}  R2={results[name]['r2']:.3f}")
        if best is None or results[name]["r2"] > results[best[0]]["r2"]:
            best = (name, pipe)
    return best[0], best[1], results, len(df)


MODEL_NAME, MODEL, RESULTS, N_ROWS = train()
print(f"Best model: {MODEL_NAME}. Open http://127.0.0.1:5000")


@app.route("/")
def home():
    return send_file("index.html")


@app.route("/metrics")
def metrics():
    return jsonify(model=MODEL_NAME, rows=N_ROWS, **RESULTS[MODEL_NAME], all=RESULTS)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        d = request.get_json()
        row = {
            "area": float(d["area"]),
            "bedrooms": int(d["bedrooms"]),
            "bathrooms": int(d["bathrooms"]),
            "stories": int(d["stories"]),
            "parking": int(d["parking"]),
            "furnishingstatus": d["furnishingstatus"],
        }
        for col in BINARY:
            row[col] = 1 if d[col] in (True, "yes", 1) else 0
        if not 100 <= row["area"] <= 100000:
            return jsonify(error="Area must be between 100 and 100,000 sq ft."), 400
        if row["furnishingstatus"] not in FURNISHING:
            return jsonify(error="Invalid furnishing status."), 400
        if min(row["bedrooms"], row["bathrooms"], row["stories"]) < 1 or row["parking"] < 0:
            return jsonify(error="Rooms and stories must be at least 1."), 400

        price = float(MODEL.predict(pd.DataFrame([row]))[0])
        return jsonify(price=round(max(price, 0)), mae=round(RESULTS[MODEL_NAME]["mae"]), model=MODEL_NAME)
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please fill in all fields with valid values."), 400


if __name__ == "__main__":
    app.run(debug=True)

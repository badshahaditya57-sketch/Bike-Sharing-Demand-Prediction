"""
bike_utils.py
-------------
Shared helpers used by eda.py, train_model.py, app.py and the notebook.

Keeping the preprocessing in ONE place guarantees that the data the web app
sends to the model is processed exactly like the training data.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bike_sharing.csv"
MODEL_PATH = ROOT / "models" / "best_model.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"
RESULTS_DIR = ROOT / "results"
VIZ_DIR = RESULTS_DIR / "visualizations"
RANDOM_STATE = 42

# ----------------------------------------------------------------- columns
# Original CSV headers -> clean, code-friendly names
COLUMN_MAP = {
    "Date": "Date",
    "Rented Bike Count": "Rented_Bike_Count",
    "Hour": "Hour",
    "Temperature(°C)": "Temperature",
    "Humidity(%)": "Humidity",
    "Wind speed (m/s)": "Wind_Speed",
    "Visibility (10m)": "Visibility",
    "Dew point temperature(°C)": "Dew_Point",
    "Solar Radiation (MJ/m2)": "Solar_Radiation",
    "Rainfall(mm)": "Rainfall",
    "Snowfall (cm)": "Snowfall",
    "Seasons": "Season",
    "Holiday": "Holiday",
    "Functioning Day": "Functioning_Day",
}

TARGET = "Rented_Bike_Count"
NUMERIC_FEATURES = [
    "Temperature", "Humidity", "Wind_Speed", "Visibility",
    "Dew_Point", "Solar_Radiation", "Rainfall", "Snowfall",
]
CATEGORICAL_FEATURES = ["Season", "Holiday", "Functioning_Day"]
# Model inputs = exactly the 12 values the user can enter in the web app.
FEATURES = ["Hour"] + NUMERIC_FEATURES + CATEGORICAL_FEATURES

SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
HOLIDAY_OPTIONS = ["No Holiday", "Holiday"]
FUNCTIONING_OPTIONS = ["Yes", "No"]

# Pretty labels for charts and the app
LABELS = {
    "Rented_Bike_Count": "Rented Bike Count",
    "Hour": "Hour of Day",
    "Temperature": "Temperature (°C)",
    "Humidity": "Humidity (%)",
    "Wind_Speed": "Wind Speed (m/s)",
    "Visibility": "Visibility (10 m units)",
    "Dew_Point": "Dew Point Temp. (°C)",
    "Solar_Radiation": "Solar Radiation (MJ/m²)",
    "Rainfall": "Rainfall (mm)",
    "Snowfall": "Snowfall (cm)",
    "Season": "Season",
    "Holiday": "Holiday Status",
    "Functioning_Day": "Functioning Day",
}


# ----------------------------------------------------------------- data
def load_data(path=DATA_PATH):
    """Load the CSV, clean column names, parse dates and add calendar features.

    The result is sorted chronologically (Date + Hour), which is required for a
    time-based train/test split.
    """
    raw = None
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            raw = pd.read_csv(path, encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    raw.columns = raw.columns.str.strip()
    df = raw.rename(columns=COLUMN_MAP)

    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df["Datetime"] = df["Date"] + pd.to_timedelta(df["Hour"], unit="h")
    df = df.sort_values("Datetime").reset_index(drop=True)

    # Calendar features (used for EDA; the web app has no date input)
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.strftime("%b")
    df["Day_Of_Week"] = df["Date"].dt.dayofweek          # Monday = 0
    df["Day_Name"] = df["Date"].dt.strftime("%a")
    df["Weekend"] = (df["Day_Of_Week"] >= 5).astype(int)
    return df


def chronological_split(df, test_size=0.2):
    """First (1 - test_size) of the timeline = train, last part = test."""
    cut = int(len(df) * (1 - test_size))
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


# ----------------------------------------------------------------- pipeline
def build_preprocessor(linear=False):
    """ColumnTransformer that handles numeric and categorical columns.

    linear=True  : scale numbers and treat Hour as a category (one-hot), because
                   demand vs. hour is NOT a straight line (two rush-hour peaks).
    linear=False : tree models need no scaling and can learn Hour as a number.
    """
    cat_cols = CATEGORICAL_FEATURES + (["Hour"] if linear else [])
    num_cols = NUMERIC_FEATURES + ([] if linear else ["Hour"])
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler() if linear else "passthrough", num_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first" if linear else None,
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ]
    )


def make_models():
    """The four required models, each wrapped with its own preprocessing."""
    return {
        "Linear Regression": Pipeline([
            ("preprocess", build_preprocessor(linear=True)),
            ("model", LinearRegression()),
        ]),
        "Random Forest": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Extra Trees": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", ExtraTreesRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocess", build_preprocessor()),
            ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
        ]),
    }


# ----------------------------------------------------------------- predict / evaluate
def predict_demand(model, X):
    """Predict bike counts. A count can't be negative, so clip at 0."""
    return np.clip(model.predict(X[FEATURES]), 0, None)


def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }

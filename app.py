"""
app.py - Streamlit dashboard for "Bike Sharing Demand Prediction Using Machine Learning"

Run:  streamlit run app.py
(Run `python eda.py` and `python train_model.py` once first, so the charts and model exist.)
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from bike_utils import (
    DATA_PATH, FEATURES, FUNCTIONING_OPTIONS, HOLIDAY_OPTIONS, META_PATH, MODEL_PATH, RESULTS_DIR,
    SEASONS, TARGET, VIZ_DIR, load_data, predict_demand,
)

st.set_page_config(page_title="Bike Sharing Demand Predictor", page_icon="🚲", layout="wide")

st.markdown(
    """
    <style>
    .hero {background: linear-gradient(120deg, #0b3c5d 0%, #1f77b4 60%, #17a2b8 100%);
           padding: 1.6rem 2rem; border-radius: 14px; color: white; margin-bottom: 1rem;}
    .hero h1 {color: white; margin: 0; font-size: 2.1rem;}
    .hero p {color: #e8f4fa; margin: .4rem 0 0 0; font-size: 1.05rem;}
    .result-card {background: #eaf6fb; border-left: 6px solid #1f77b4; border-radius: 10px;
                  padding: 1.1rem 1.4rem; color: #0b3c5d;}
    .result-card h2 {margin: 0; font-size: 2.6rem; color: #0b3c5d;}
    .result-card span {font-size: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- cached loaders
@st.cache_data
def get_data():
    return load_data(DATA_PATH)


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_json(path):
    return json.loads(open(path, encoding="utf-8").read())


needed = [MODEL_PATH, META_PATH, RESULTS_DIR / "model_comparison.csv", RESULTS_DIR / "eda_insights.json"]
if not all(p.exists() for p in needed):
    st.error("Model or result files are missing. Run these two commands in the project folder, "
             "then refresh this page:\n\n`python eda.py`\n\n`python train_model.py`")
    st.stop()

try:
    model = get_model()
except Exception as err:  # e.g. a different scikit-learn version than the one used for training
    st.error(f"The saved model could not be loaded ({err}). Re-create it with `python train_model.py`.")
    st.stop()

df = get_data()
meta = get_json(META_PATH)
insights = get_json(RESULTS_DIR / "eda_insights.json")
overview = get_json(RESULTS_DIR / "data_overview.json")
results = pd.read_csv(RESULTS_DIR / "model_comparison.csv")

# ----------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
      <h1>🚲 Bike Sharing Demand Prediction</h1>
      <p>Machine-learning dashboard that explores hourly bike-rental data and predicts
         how many bikes will be rented for given weather and calendar conditions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_intro, tab_data, tab_eda, tab_models, tab_predict = st.tabs(
    ["🏠 Introduction", "📊 Dataset", "📈 EDA Charts", "🤖 Model Results", "🔮 Predict Demand"]
)

# ================================================================= Introduction
with tab_intro:
    st.header("Project introduction")
    st.write(
        "Bike-sharing systems need the right number of bikes available at the right time. "
        "This project uses **one year of hourly rental records (Dec 2017 - Nov 2018)** together with weather "
        "and calendar information to predict the **Rented Bike Count** for any given hour."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hourly records", f"{overview['rows']:,}")
    c2.metric("Input features", len(FEATURES))
    c3.metric("Best model", meta["best_model"])
    c4.metric("Test R² score", f"{meta['test_metrics']['R2']:.3f}")

    st.subheader("Workflow")
    st.markdown(
        """
        1. **Data checks** - shape, types, missing values, duplicates, outliers.
        2. **EDA** - 10 charts to understand what drives demand.
        3. **Preprocessing** - one-hot encoding for categories, scaling for Linear Regression.
        4. **Chronological split** - train on the past, test on the future (no shuffling).
        5. **Model comparison** - Linear Regression, Random Forest, Extra Trees, Gradient Boosting.
        6. **Tuning & selection** - time-aware cross-validation, best model chosen on the test set.
        7. **Prediction** - the *Predict Demand* tab uses the saved model.
        """
    )

# ================================================================= Dataset
with tab_data:
    st.header("Dataset overview")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{overview['rows']:,}")
    c2.metric("Columns", overview["columns_in_csv"])
    c3.metric("Missing values", overview["missing_values"])
    c4.metric("Duplicate rows", overview["duplicate_rows"])
    c5.metric("Period", f"{overview['date_start'][:7]} to {overview['date_end'][:7]}")

    st.subheader("First 15 rows")
    st.dataframe(df[["Date", "Hour", TARGET] + FEATURES[1:]].head(15))

    st.subheader("What each column means")
    st.dataframe(pd.DataFrame({
        "Column": ["Date", "Rented Bike Count (target)", "Hour", "Temperature", "Humidity", "Wind Speed",
                   "Visibility", "Dew Point Temperature", "Solar Radiation", "Rainfall", "Snowfall",
                   "Seasons", "Holiday", "Functioning Day"],
        "Meaning": ["Calendar date (dd/mm/yyyy)", "Bikes rented in that hour", "Hour of the day (0-23)",
                    "Air temperature in °C", "Relative humidity in %", "Wind speed in m/s",
                    "Visibility in units of 10 m (2000 = 20 km)", "Dew point in °C",
                    "Solar radiation in MJ/m²", "Rainfall in mm", "Snowfall in cm",
                    "Winter / Spring / Summer / Autumn", "Holiday or No Holiday",
                    "Yes = system operating, No = system closed"],
    }))

    st.subheader("Statistical summary")
    st.dataframe(df[["Rented_Bike_Count"] + FEATURES[:-3]].describe().T.round(2))

    st.subheader("Outlier check (IQR rule)")
    st.caption("Outliers were inspected but NOT deleted: they are real observations (e.g. rush hours or storms).")
    st.dataframe(pd.DataFrame(overview["outliers_iqr"]).T.rename(columns={"count": "Outlier hours", "percent": "% of rows"}))

# ================================================================= EDA
with tab_eda:
    st.header("Exploratory data analysis")
    for item in insights:
        st.subheader(item["title"])
        st.image(str(VIZ_DIR / item["file"]))
        st.info(item["observation"])

# ================================================================= Models
with tab_models:
    st.header("Model comparison")
    st.write(
        f"**Training period:** {meta['train_period'][0]} to {meta['train_period'][1]} ({meta['train_rows']:,} hours)  \n"
        f"**Test period:** {meta['test_period'][0]} to {meta['test_period'][1]} ({meta['test_rows']:,} hours) - "
        "the most recent 20% of the timeline, never shown to the model during training."
    )
    st.dataframe(results)
    st.image(str(VIZ_DIR / "model_comparison.png"))

    st.subheader("🏆 Best model")
    m = meta["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model", f"{meta['best_model']} ({meta['best_version']})")
    c2.metric("MAE", f"{m['MAE']:.1f} bikes")
    c3.metric("RMSE", f"{m['RMSE']:.1f} bikes")
    c4.metric("R²", f"{m['R2']:.3f}")
    if meta["best_params"]:
        st.write("Tuned hyperparameters:")
        st.json(meta["best_params"])
    st.caption(meta["note"])

    st.info(
        f"Important context: the test period contains only {list(meta['test_seasons'])[0]} days, while the training "
        f"period holds just {meta['train_seasons'].get('Autumn', 0)} hours of Autumn. Models therefore had to predict a "
        "season they had barely seen, so read the scores with that in mind. A randomly shuffled split would look "
        "better but would leak future information into training, so it was deliberately not used."
    )

    c1, c2 = st.columns(2)
    c1.image(str(VIZ_DIR / "actual_vs_predicted.png"))
    c2.image(str(VIZ_DIR / "feature_importance.png"))
    st.caption("Feature importance is measured on the test period. Season shows ~0 only because the test period "
               "contains a single season, so shuffling it changes nothing - it does not mean Season is unimportant.")
    st.image(str(VIZ_DIR / "test_timeseries.png"))
    st.image(str(VIZ_DIR / "residuals.png"))

# ================================================================= Predict
with tab_predict:
    st.header("Predict bike rentals")
    st.write("Enter the conditions for one hour and the saved model will estimate the number of rented bikes.")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            hour = st.slider("Hour of day", 0, 23, 18)
            temp = st.slider("Temperature (°C)", -20.0, 42.0, 22.0, 0.5)
            humidity = st.slider("Humidity (%)", 0, 100, 55)
            wind = st.slider("Wind speed (m/s)", 0.0, 10.0, 1.5, 0.1)
        with c2:
            visibility = st.slider("Visibility (10 m units; 2000 = 20 km)", 0, 2000, 1800, 10)
            dew = st.slider("Dew point temperature (°C)", -35.0, 30.0, 12.0, 0.5)
            solar = st.slider("Solar radiation (MJ/m²)", 0.0, 4.0, 0.5, 0.01)
            rain = st.slider("Rainfall (mm)", 0.0, 40.0, 0.0, 0.5)
        with c3:
            snow = st.slider("Snowfall (cm)", 0.0, 10.0, 0.0, 0.1)
            season = st.selectbox("Season", SEASONS, index=2)
            holiday = st.selectbox("Holiday status", HOLIDAY_OPTIONS)
            functioning = st.selectbox("Functioning day", FUNCTIONING_OPTIONS)
        submitted = st.form_submit_button("Predict rentals")

    if submitted:
        row = pd.DataFrame([{
            "Hour": hour, "Temperature": temp, "Humidity": humidity, "Wind_Speed": wind,
            "Visibility": visibility, "Dew_Point": dew, "Solar_Radiation": solar, "Rainfall": rain,
            "Snowfall": snow, "Season": season, "Holiday": holiday, "Functioning_Day": functioning,
        }])[FEATURES]
        pred = float(predict_demand(model, row)[0])

        if dew > temp:
            st.warning("The dew point is higher than the air temperature, which is physically unusual. "
                       "The prediction is still shown, but please double-check your inputs.")

        q = meta["target_quantiles"]
        level = "Low" if pred < q["0.25"] else ("High" if pred > q["0.75"] else "Moderate")
        typical = float(df.loc[df["Hour"] == hour, TARGET].mean())

        left, right = st.columns([1, 1.4])
        with left:
            st.markdown(
                f'<div class="result-card"><span>Predicted rented bikes</span>'
                f"<h2>{pred:,.0f}</h2><span>Demand level: <b>{level}</b> "
                f"(low &lt; {q['0.25']:.0f}, high &gt; {q['0.75']:.0f} bikes/hour in the data)</span></div>",
                unsafe_allow_html=True,
            )
            st.metric(f"Average at {hour}:00 in the dataset", f"{typical:,.0f}", delta=f"{pred - typical:+,.0f} vs average")
            st.caption(f"Typical error of this model on unseen data: about ±{meta['test_metrics']['MAE']:.0f} bikes "
                       f"(MAE; RMSE {meta['test_metrics']['RMSE']:.0f}). Treat the result as an estimate.")
            if functioning == "No":
                st.caption("On non-functioning days the system is closed, so demand is expected to be near zero.")
        with right:
            day = pd.concat([row] * 24, ignore_index=True)
            day["Hour"] = range(24)
            curve = predict_demand(model, day)
            fig, ax = plt.subplots(figsize=(7.5, 3.8))
            ax.plot(range(24), curve, marker="o", color="#1f77b4", lw=2)
            ax.scatter([hour], [pred], color="#d62728", s=110, zorder=5, label="Your selected hour")
            ax.set(title="Predicted demand across the day (same weather & calendar inputs)",
                   xlabel="Hour of day", ylabel="Predicted rented bikes", xticks=range(0, 24, 2))
            ax.grid(alpha=0.3)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

        with st.expander("See the exact input row sent to the model"):
            st.dataframe(row)

st.divider()
st.caption("Bike Sharing Demand Prediction · Python, Pandas, Scikit-learn, Matplotlib, Seaborn, Streamlit")

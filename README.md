# 🚲 Bike Sharing Demand Prediction Using Machine Learning

A complete college-level machine learning project that predicts the **number of rented bikes per hour** from weather and calendar information, using the hourly bike-rental dataset (`data/bike_sharing.csv`, 8,760 rows, Dec 2017 – Nov 2018). It includes data checks, 10 EDA charts, four regression models, time-aware tuning, evaluation, and an interactive **Streamlit** dashboard with a prediction form.

## 1. Project structure

```
Bike_Sharing_Prediction/
├── data/bike_sharing.csv              # your uploaded dataset (unchanged)
├── models/
│   ├── best_model.pkl                 # full pipeline: preprocessing + best model
│   └── model_metadata.json            # best model name, parameters, metrics, input ranges
├── notebooks/bike_sharing_analysis.ipynb   # step-by-step analysis (executed, with outputs)
├── results/
│   ├── model_comparison.csv           # all models, all four metrics
│   ├── test_predictions.csv           # actual vs predicted on the test period
│   ├── feature_importance.csv
│   ├── experiment_calendar_features.csv
│   ├── eda_insights.json, data_overview.json
│   └── visualizations/                # 10 EDA charts + 5 model-evaluation charts (PNG)
├── bike_utils.py                      # shared: data loading, preprocessing pipeline, models, metrics
├── eda.py                             # draws the 10 EDA charts + computes the written observations
├── train_model.py                     # trains, tunes, evaluates, saves the model
├── experiment_calendar_features.py    # optional extra experiment (weekday/weekend)
├── app.py                             # Streamlit web application
├── requirements.txt
└── README.md
```

A separate `preprocessor.pkl` is **not needed**: the preprocessing is part of the saved pipeline in `best_model.pkl`, which guarantees that the app transforms inputs exactly as during training.

## 2. Installation and how to run

Requires Python 3.9+.

```bash
# 1. open a terminal in the project folder
cd Bike_Sharing_Prediction

# 2. (recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate      # macOS / Linux

# 3. install the libraries
pip install -r requirements.txt

# 4. generate the EDA charts and insights (a few seconds)
python eda.py

# 5. train, tune, evaluate and save the model (about 2-5 minutes)
python train_model.py

# 6. launch the web app (opens in your browser)
streamlit run app.py
```

> **Important:** run step 5 on your own computer even though a trained `best_model.pkl` is included. A pickled model can fail to load if your scikit-learn version differs from the one that created it; re-training takes only a few minutes and fixes this. (The app shows a clear message if loading fails.)

To explore interactively: `pip install jupyter` then `jupyter notebook notebooks/bike_sharing_analysis.ipynb` (run it from the `notebooks` folder).

## 3. What the project does, step by step

1. **Data understanding.** 8,760 hourly rows × 14 columns, 8,760 after cleaning (nothing removed). **0 missing values, 0 duplicate rows.** Target: `Rented Bike Count` (mean ≈ 705, right-skewed, max 3,556).
2. **Preprocessing.** `Date` (dd/mm/yyyy) converted to datetime and combined with `Hour`; data sorted chronologically; `Month`, `Day_Of_Week`, `Weekend` added for EDA. Categorical columns one-hot encoded **inside the pipeline**. Outliers were checked (IQR rule) but kept because they are real rush-hour peaks.
3. **EDA.** 10 charts, each with computed observations (see `results/visualizations/` and the *EDA Charts* tab).
4. **Models.** Linear Regression, Random Forest, Extra Trees, Gradient Boosting - each in a pipeline. Linear Regression gets scaled numbers and a one-hot `Hour`; tree models use `Hour` as a number.
5. **Chronological split.** First 80% of the timeline (**2017-12-01 → 2018-09-18**, 7,008 hours) trains; last 20% (**2018-09-19 → 2018-11-30**, 1,752 hours) tests. No shuffling, so no future data leaks into training.
6. **Tuning.** `RandomizedSearchCV` with `TimeSeriesSplit` (4 folds, training period only) for the three tree models.
7. **Evaluation.** MAE, MSE, RMSE, R² on the test set; best model = lowest test RMSE.
8. **Deployment.** The winning configuration is refit on all 12 months and saved; the app uses it.

## 4. Actual results (from running `train_model.py`)

Test period: the most recent 20% of the timeline.

| Rank | Model | Version | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|---|---|
| 1 | Extra Trees | Tuned | 199.51 | 84,565.70 | 290.80 | 0.7752 |
| 2 | Extra Trees | Baseline | 199.94 | 84,608.53 | 290.88 | 0.7751 |
| 3 | Linear Regression | Baseline | 234.05 | 107,350.84 | 327.64 | 0.7146 |
| 4 | Random Forest | Tuned | 254.73 | 133,839.45 | 365.84 | 0.6442 |
| 5 | Random Forest | Baseline | 257.76 | 135,241.30 | 367.75 | 0.6405 |
| 6 | Gradient Boosting | Tuned | 264.82 | 142,651.74 | 377.69 | 0.6208 |
| 7 | Gradient Boosting | Baseline | 274.43 | 154,220.19 | 392.71 | 0.5900 |

**Best model: Extra Trees (Tuned)** - MAE 199.51, RMSE 290.80, R² 0.7752. Tuned parameters: `{'n_estimators': 250, 'min_samples_leaf': 1, 'max_features': 1.0, 'max_depth': 10}`.

Honest reading of these results:
* Extra Trees beat all other models; **tuning changed scores very little** (e.g. Extra Trees RMSE 290.88 → 290.80). The choice of model type mattered more than its settings.
* **Linear Regression beat Random Forest and Gradient Boosting.** The test period is entirely **Autumn**, while the training period contains only 432 hours of Autumn. Tree models can't extrapolate beyond what they saw, which makes this a hard test. This is a consequence of the time-based split on a single year of data, not a bug.
* Cross-validation RMSE on the training period (Random Forest 371.94, Extra Trees 399.62, Gradient Boosting 360.81) does **not** rank the models the same way as the test set. The CV folds cover winter/spring, so they are a noisy guide; this is why we report test-set results.
* The model follows the daily rhythm well but **under-predicts sharp weekday rush-hour peaks** (see `results/visualizations/test_timeseries.png`).
* Most important inputs (permutation importance on the test set): Functioning Day, Hour of Day, Temperature (°C), Humidity (%), Solar Radiation (MJ/m²). `Season` shows 0 only because the test period has a single season - it does not mean Season is unimportant.
* The reported metrics come from the model trained on the first 80%; `best_model.pkl` is the same configuration refit on all data for the app, so its future accuracy can't be measured on this dataset.

### Extra experiment - would a date field help?
The app has no date input (as specified), so the main model uses the 12 required inputs. Adding calendar information on the same split:

| Feature set | MAE | MSE | RMSE | R2 |
|---|---|---|---|---|
| 12 required inputs | 201.46 | 84,517.21 | 290.72 | 0.7753 |
| + Weekend flag | 179.63 | 67,166.49 | 259.16 | 0.8214 |
| + Weekend flag + Day of week | 178.06 | 70,215.96 | 264.98 | 0.8133 |

A weekday/weekend flag improves R² from 0.775 to 0.821. This is a good "future work" point for your presentation.

## 5. Using the web app

`streamlit run app.py` opens five tabs: **Introduction**, **Dataset** (shape, columns, summary, outliers), **EDA Charts** (all 10 charts with observations), **Model Results** (comparison table, best model, evaluation charts) and **Predict Demand**. In the last tab, enter the 12 inputs (hour, temperature, humidity, wind speed, visibility, dew point, solar radiation, rainfall, snowfall, season, holiday status, functioning day) and click **Predict rentals** to get the expected number of bikes, a Low/Moderate/High demand level, a comparison with the average for that hour, and a 24-hour demand curve.

## 6. Screenshots

All charts in `results/visualizations/` were generated by actually running the code (EDA charts, `model_comparison.png`, `actual_vs_predicted.png`, `test_timeseries.png`, `residuals.png`, `feature_importance.png`). **Screenshots of the running Streamlit app are not included** - please take them yourself after `streamlit run app.py` (e.g. the Predict tab with a sample input) for your report.

## 7. Questions you may be asked in the presentation

* **Why a chronological split?** Rows are hourly time-series data; shuffling would let the model "see the future" and give unrealistically good scores.
* **Why keep outliers and non-functioning days?** They are valid observations (rush hours; closed days with 0 rentals). Tree models learn the "closed = 0" rule easily.
* **Why does Linear Regression use one-hot `Hour`?** Demand vs hour is a curve with two peaks (about 8:00 and 18:00); a single straight-line coefficient can't capture that.
* **Why is R² only ≈ 0.78?** One year of data, an Autumn-only test period, weather only, no weekday information (see the experiment above).
* **Is there data leakage?** No: split is by time, tuning uses only training data, preprocessing is fitted on training data inside the pipeline.

## 8. Known limitations
Only one year of data (no yearly trend); a single-season test period; few holidays (18 days); humidity has a handful of 0% readings (17 hours, in May 2018) that look like sensor glitches and were kept; predictions are estimates, not guarantees.

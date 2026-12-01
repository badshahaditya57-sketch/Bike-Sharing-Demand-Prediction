"""
experiment_calendar_features.py
-------------------------------
Optional extra experiment: does knowing the day type (weekday/weekend) help?
Uses the tuned Extra Trees settings found by train_model.py and the SAME chronological split.
The web app keeps the 12 required inputs; this only shows what a date field could add.
Run:  python experiment_calendar_features.py   ->  results/experiment_calendar_features.csv
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from bike_utils import FEATURES, META_PATH, RANDOM_STATE, RESULTS_DIR, TARGET, chronological_split, evaluate, load_data

df = load_data()
train, test = chronological_split(df)
params = json.loads(META_PATH.read_text())["all_best_params"]["Extra Trees"]

rows = []
for name, extra in [("12 required inputs", []), ("+ Weekend flag", ["Weekend"]),
                    ("+ Weekend flag + Day of week", ["Weekend", "Day_Of_Week"])]:
    X_tr = pd.get_dummies(train[FEATURES + extra])
    X_te = pd.get_dummies(test[FEATURES + extra]).reindex(columns=X_tr.columns, fill_value=0)
    model = ExtraTreesRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params).fit(X_tr, train[TARGET])
    pred = np.clip(model.predict(X_te), 0, None)
    rows.append({"Feature set": name, **{k: round(v, 4 if k == "R2" else 2) for k, v in evaluate(test[TARGET], pred).items()}})

out = pd.DataFrame(rows)
out.to_csv(RESULTS_DIR / "experiment_calendar_features.csv", index=False)
print(out.to_string(index=False))

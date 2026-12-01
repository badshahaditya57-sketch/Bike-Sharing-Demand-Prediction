"""
train_model.py
--------------
Trains and compares the four regression models, tunes the tree models,
selects the best one on the TEST set, and saves everything the app needs.

Run:  python train_model.py
Every number printed or saved here comes from actual model execution.
"""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from bike_utils import (
    FEATURES, LABELS, META_PATH, MODEL_PATH, RANDOM_STATE, RESULTS_DIR, TARGET, VIZ_DIR,
    chronological_split, evaluate, load_data, make_models, predict_demand,
)

# Small search spaces so tuning finishes in a few minutes on a normal laptop.
TUNING = {
    "Random Forest": (8, {
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": [1.0, 0.7, 0.5],
    }),
    "Extra Trees": (8, {
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": [1.0, 0.7, 0.5],
    }),
    "Gradient Boosting": (10, {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [2, 3, 4, 5],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__min_samples_leaf": [1, 5, 10],
    }),
}


def clean(params):
    """Make sklearn params JSON-friendly and readable."""
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def main():
    t0 = time.time()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 1. data + chronological split
    df = load_data()
    train, test = chronological_split(df, test_size=0.2)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    print(f"Train: {train['Datetime'].min():%Y-%m-%d} -> {train['Datetime'].max():%Y-%m-%d}  ({len(train):,} rows)")
    print(f"Test : {test['Datetime'].min():%Y-%m-%d} -> {test['Datetime'].max():%Y-%m-%d}  ({len(test):,} rows)")
    print("Seasons in test :", test["Season"].value_counts().to_dict())
    print("Seasons in train:", train["Season"].value_counts().to_dict())

    rows, fitted, cv_scores = [], {}, {}

    # ---------------------------------------------------------- 2. baseline models
    print("\n[1/3] Baseline models")
    for name, pipe in make_models().items():
        pipe.fit(X_train, y_train)
        m = evaluate(y_test, predict_demand(pipe, X_test))
        rows.append({"Model": name, "Version": "Baseline", **m})
        fitted[(name, "Baseline")] = pipe
        print(f"  {name:<18} RMSE={m['RMSE']:.1f}  R2={m['R2']:.3f}")

    # ---------------------------------------------------------- 3. tuning (time-aware CV, train data only)
    print("\n[2/3] Hyperparameter tuning with TimeSeriesSplit (training data only)")
    cv = TimeSeriesSplit(n_splits=4)
    best_params = {}
    for name, (n_iter, space) in TUNING.items():
        search = RandomizedSearchCV(
            make_models()[name], space, n_iter=n_iter, cv=cv,
            scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, n_jobs=1,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        m = evaluate(y_test, predict_demand(best, X_test))
        rows.append({"Model": name, "Version": "Tuned", **m})
        fitted[(name, "Tuned")] = best
        best_params[name] = clean(search.best_params_)
        cv_scores[name] = round(-search.best_score_, 2)
        print(f"  {name:<18} CV RMSE={-search.best_score_:.1f} | test RMSE={m['RMSE']:.1f}  R2={m['R2']:.3f}  {best_params[name]}")

    # ---------------------------------------------------------- 4. comparison table + best model
    res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    res[["MAE", "MSE", "RMSE"]] = res[["MAE", "MSE", "RMSE"]].round(2)
    res["R2"] = res["R2"].round(4)
    res.insert(0, "Rank", res.index + 1)
    res.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\nModel comparison (sorted by test RMSE):\n", res.to_string(index=False))

    best_row = res.iloc[0]
    best_name, best_version = best_row["Model"], best_row["Version"]
    best_pipe = fitted[(best_name, best_version)]
    print(f"\nBEST MODEL (lowest test RMSE): {best_name} [{best_version}]")

    y_pred = predict_demand(best_pipe, X_test)
    pd.DataFrame({"Datetime": test["Datetime"].values, "Actual": y_test.values,
                  "Predicted": y_pred.round(1)}).to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    # ---------------------------------------------------------- 5. charts
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 13})
    label = res["Model"] + "\n(" + res["Version"] + ")"
    colors = ["#2ca02c" if i == 0 else "#1f77b4" for i in range(len(res))]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col, title in zip(axes, ["MAE", "RMSE", "R2"],
                              ["MAE (lower is better)", "RMSE (lower is better)", "R² Score (higher is better)"]):
        bars = ax.barh(label[::-1], res[col][::-1], color=colors[::-1])
        ax.bar_label(bars, fmt="%.3f" if col == "R2" else "%.0f", padding=3)
        ax.set(title=title, xlabel=col, xlim=(0, res[col].max() * 1.2))
    fig.suptitle("Model Comparison on the Chronological Test Set (best model in green)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "model_comparison.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_test, y_pred, alpha=0.35, s=14, color="#1f77b4")
    lim = max(y_test.max(), y_pred.max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", label="Perfect prediction")
    ax.set(title=f"Actual vs Predicted - {best_name}", xlabel="Actual rented bikes",
           ylabel="Predicted rented bikes", xlim=(0, lim), ylim=(0, lim))
    ax.legend()
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "actual_vs_predicted.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    last = test.iloc[-14 * 24:]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(last["Datetime"], last[TARGET], label="Actual", color="#1f77b4", lw=1.8)
    ax.plot(last["Datetime"], y_pred[-14 * 24:], label="Predicted", color="#ff7f0e", lw=1.8)
    ax.set(title=f"Last 14 Days of the Test Period - Actual vs Predicted ({best_name})",
           xlabel="Date", ylabel="Rented bikes per hour")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "test_timeseries.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    resid = y_test.values - y_pred
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(resid, bins=40, kde=True, color="#17a2b8", ax=ax[0])
    ax[0].axvline(0, color="red", ls="--")
    ax[0].set(title="Residual Distribution (Actual - Predicted)", xlabel="Error (bikes)", ylabel="Number of hours")
    ax[1].scatter(y_pred, resid, alpha=0.35, s=14, color="#1f77b4")
    ax[1].axhline(0, color="red", ls="--")
    ax[1].set(title="Residuals vs Predicted", xlabel="Predicted bikes", ylabel="Error (bikes)")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "residuals.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    imp = permutation_importance(best_pipe, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE,
                                 scoring="neg_root_mean_squared_error")
    imp_df = pd.DataFrame({"Feature": [LABELS[f] for f in FEATURES], "Importance": imp.importances_mean,
                           "Std": imp.importances_std}).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(imp_df["Feature"], imp_df["Importance"], xerr=imp_df["Std"], color="#2ca02c")
    ax.set(title=f"Permutation Feature Importance - {best_name}",
           xlabel="Increase in test RMSE when the feature is shuffled (bikes)")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "feature_importance.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    imp_df.sort_values("Importance", ascending=False).to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    # ---------------------------------------------------------- 6. final model for the app
    # The evaluation above used a model trained on the first ~80% of the timeline.
    # For deployment we refit the SAME configuration on all 12 months so the app
    # also knows the late-autumn period that was held out for testing.
    print("\n[3/3] Refitting the winning configuration on all data for the web app")
    final = clone(best_pipe).fit(df[FEATURES], df[TARGET])
    joblib.dump(final, MODEL_PATH, compress=3)

    meta = {
        "best_model": best_name, "best_version": best_version,
        "best_params": best_params.get(best_name, {}) if best_version == "Tuned" else {},
        "test_metrics": {k: float(best_row[k]) for k in ["MAE", "MSE", "RMSE", "R2"]},
        "cv_rmse_tuned": cv_scores,
        "all_best_params": best_params,
        "train_period": [f"{train['Datetime'].min():%Y-%m-%d}", f"{train['Datetime'].max():%Y-%m-%d}"],
        "test_period": [f"{test['Datetime'].min():%Y-%m-%d}", f"{test['Datetime'].max():%Y-%m-%d}"],
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_seasons": test["Season"].value_counts().to_dict(),
        "train_seasons": train["Season"].value_counts().to_dict(),
        "features": FEATURES,
        "ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())]
                   for c in FEATURES if c not in ("Season", "Holiday", "Functioning_Day")},
        "target_quantiles": {str(q): float(df[TARGET].quantile(q)) for q in (0.25, 0.5, 0.75)},
        "note": "Metrics come from the model trained on the first 80% of the timeline; "
                "best_model.pkl is the same configuration refit on all data.",
    }
    META_PATH.write_text(json.dumps(meta, indent=2, default=str))
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"Saved {MODEL_PATH.name} ({size_mb:.1f} MB) and {META_PATH.name}.  Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

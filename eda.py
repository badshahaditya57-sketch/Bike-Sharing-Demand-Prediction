"""
eda.py
------
Exploratory Data Analysis. Every plot_* function returns a Matplotlib figure,
so the same code is used by the notebook and by this script
(`python eda.py` saves all charts into results/visualizations/).

All numbers in the written observations are computed from the data - nothing
is typed in by hand.
"""
import json

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from bike_utils import (
    FUNCTIONING_OPTIONS, HOLIDAY_OPTIONS, LABELS, NUMERIC_FEATURES, RESULTS_DIR,
    SEASONS, TARGET, VIZ_DIR, load_data,
)

BLUE, TEAL, ORANGE, RED, GREY = "#1f77b4", "#17a2b8", "#ff7f0e", "#d62728", "#6c757d"
SEASON_COLORS = {"Winter": "#4c78a8", "Spring": "#72b043", "Summer": "#f58518", "Autumn": "#b0623a"}
YLAB = "Rented Bike Count (bikes per hour)"


def _style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.titlesize": 13})


# ------------------------------------------------------------------ 1
def plot_distribution(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [2, 1]})
    sns.histplot(df[TARGET], bins=40, kde=True, color=BLUE, ax=ax[0])
    ax[0].axvline(df[TARGET].mean(), color=RED, ls="--", label=f"Mean = {df[TARGET].mean():.0f}")
    ax[0].axvline(df[TARGET].median(), color=ORANGE, ls="--", label=f"Median = {df[TARGET].median():.0f}")
    ax[0].set(title="Distribution of Hourly Bike Rentals", xlabel=YLAB, ylabel="Number of hours")
    ax[0].legend()
    sns.boxplot(y=df[TARGET], color=TEAL, ax=ax[1])
    ax[1].set(title="Box Plot (outlier check)", ylabel=YLAB, xlabel="")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 2
def plot_hour(df):
    g = df.groupby("Hour")[TARGET].mean()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(g.index, g.values, marker="o", color=BLUE, lw=2.5)
    ax.fill_between(g.index, g.values, alpha=0.15, color=BLUE)
    for h in (g.loc[6:10].idxmax(), g.idxmax()):
        ax.annotate(f"{h}:00\n{g[h]:.0f}", (h, g[h]), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=9, color=RED, fontweight="bold")
    ax.set(title="Average Bike Rentals by Hour of Day", xlabel="Hour of day (0-23)",
           ylabel="Average " + YLAB, xticks=range(24), ylim=(0, g.max() * 1.2))
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 3
def plot_season(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=df, x="Season", y=TARGET, order=SEASONS, hue="Season",
                palette=SEASON_COLORS, legend=False, ax=ax[0])
    ax[0].set(title="Rental Distribution by Season", xlabel="Season", ylabel=YLAB)
    m = df.groupby("Season")[TARGET].mean().reindex(SEASONS)
    bars = ax[1].bar(m.index, m.values, color=[SEASON_COLORS[s] for s in m.index])
    ax[1].bar_label(bars, fmt="%.0f", padding=3)
    ax[1].set(title="Average Rentals by Season", xlabel="Season", ylabel="Average " + YLAB,
              ylim=(0, m.max() * 1.15))
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 4 & 5
def _scatter_with_trend(df, col, bin_width, title):
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.scatter(df[col], df[TARGET], alpha=0.18, s=10, color=GREY, label="Hourly observations")
    bins = (df[col] // bin_width) * bin_width + bin_width / 2
    trend = df.groupby(bins)[TARGET].mean()
    ax.plot(trend.index, trend.values, color=RED, lw=3, marker="o", label=f"Average per {bin_width:g}-unit bin")
    ax.set(title=title, xlabel=LABELS[col], ylabel=YLAB)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_temperature(df):
    return _scatter_with_trend(df, "Temperature", 2.5, "Bike Rentals vs Temperature")


def plot_humidity(df):
    return _scatter_with_trend(df, "Humidity", 5, "Bike Rentals vs Humidity")


# ------------------------------------------------------------------ 6
def plot_holiday(df):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    pal = {"No Holiday": BLUE, "Holiday": ORANGE}
    sns.boxplot(data=df, x="Holiday", y=TARGET, order=HOLIDAY_OPTIONS, hue="Holiday",
                palette=pal, legend=False, ax=ax[0])
    ax[0].set(title="Rental Distribution: Holiday vs Non-Holiday", xlabel="", ylabel=YLAB)
    m = df.groupby("Holiday")[TARGET].mean().reindex(HOLIDAY_OPTIONS)
    bars = ax[1].bar(m.index, m.values, color=[pal[i] for i in m.index])
    ax[1].bar_label(bars, fmt="%.0f", padding=3)
    ax[1].set(title="Average Rentals: Holiday vs Non-Holiday", xlabel="",
              ylabel="Average " + YLAB, ylim=(0, m.max() * 1.15))
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 7
def plot_functioning(df):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    pal = {"Yes": TEAL, "No": RED}
    counts = df["Functioning_Day"].value_counts()
    m = df.groupby("Functioning_Day")[TARGET].mean().reindex(FUNCTIONING_OPTIONS)
    bars = ax[0].bar([f"{k}\n(n = {counts[k]:,} hours)" for k in m.index], m.values,
                     color=[pal[k] for k in m.index])
    ax[0].bar_label(bars, fmt="%.0f", padding=3)
    ax[0].set(title="Average Rentals: Functioning vs Non-Functioning Day",
              xlabel="Is it a functioning day?", ylabel="Average " + YLAB, ylim=(0, m.max() * 1.15))
    sns.boxplot(data=df, x="Functioning_Day", y=TARGET, order=FUNCTIONING_OPTIONS, hue="Functioning_Day",
                palette=pal, legend=False, ax=ax[1])
    ax[1].set(title="Rental Distribution", xlabel="Functioning day", ylabel=YLAB)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 8
def correlation_frame(df):
    cols = ["Hour"] + NUMERIC_FEATURES + [TARGET]
    return df[cols].corr()


def plot_correlation(df):
    corr = correlation_frame(df).rename(index=LABELS, columns=LABELS)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(10.5, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                vmin=-1, vmax=1, linewidths=0.5, cbar_kws={"label": "Pearson correlation"}, ax=ax)
    ax.set_title("Correlation Heatmap of Numeric Features and Rented Bike Count")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 9
def monthly_means(df):
    return df.groupby(df["Date"].dt.to_period("M"))[TARGET].mean()


def plot_monthly(df):
    m = monthly_means(df)
    labels = [p.strftime("%b\n%Y") for p in m.index]
    fig, ax = plt.subplots(figsize=(12, 5.2))
    bars = ax.bar(labels, m.values, color=BLUE, alpha=0.75)
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.plot(labels, m.values, color=RED, marker="o", lw=2)
    ax.set(title="Monthly Bike Rental Trend (Dec 2017 - Nov 2018)", xlabel="Month",
           ylabel="Average " + YLAB, ylim=(0, m.max() * 1.15))
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ 10
def plot_weekday_weekend(df):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    g = df.assign(Day_Type=np.where(df["Weekend"] == 1, "Weekend", "Weekday")) \
          .groupby(["Hour", "Day_Type"])[TARGET].mean().reset_index()
    sns.lineplot(data=g, x="Hour", y=TARGET, hue="Day_Type", marker="o",
                 palette={"Weekday": BLUE, "Weekend": ORANGE}, ax=ax[0])
    ax[0].set(title="Hourly Demand: Weekday vs Weekend", xlabel="Hour of day (0-23)",
              ylabel="Average " + YLAB, xticks=range(0, 24, 2))
    ax[0].legend(title="")
    order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    m = df.groupby("Day_Name")[TARGET].mean().reindex(order)
    bars = ax[1].bar(m.index, m.values, color=[BLUE] * 5 + [ORANGE] * 2)
    ax[1].bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax[1].set(title="Average Rentals by Day of Week", xlabel="Day of week",
              ylabel="Average " + YLAB, ylim=(0, m.max() * 1.15))
    fig.tight_layout()
    return fig


# ================================================================== insights
CHARTS = [
    ("distribution", "1. Bike Rental Distribution", plot_distribution),
    ("hour", "2. Bike Rentals by Hour", plot_hour),
    ("season", "3. Bike Rentals by Season", plot_season),
    ("temperature", "4. Bike Rentals by Temperature", plot_temperature),
    ("humidity", "5. Bike Rentals by Humidity", plot_humidity),
    ("holiday", "6. Holiday vs Non-Holiday", plot_holiday),
    ("functioning", "7. Functioning vs Non-Functioning Days", plot_functioning),
    ("correlation", "8. Correlation Heatmap", plot_correlation),
    ("monthly", "9. Monthly Rental Trend", plot_monthly),
    ("weekday_weekend", "10. Weekday vs Weekend Demand", plot_weekday_weekend),
]


def data_overview(df):
    """Shape, types, missing values, duplicates and IQR outlier counts."""
    y = df[TARGET]
    outliers = {}
    for c in [TARGET] + NUMERIC_FEATURES:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        n = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
        outliers[c] = {"count": n, "percent": round(100 * n / len(df), 2)}
    return {
        "rows": int(len(df)), "columns_in_csv": 14,
        "date_start": str(df["Date"].min().date()), "date_end": str(df["Date"].max().date()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_mean": round(float(y.mean()), 1), "target_median": float(y.median()),
        "target_max": int(y.max()), "target_skewness": round(float(y.skew()), 2),
        "zero_rental_hours": int((y == 0).sum()),
        "outliers_iqr": outliers,
    }


def compute_insights(df):
    """Return a list of {key,title,file,observation}; all numbers come from df."""
    y = TARGET
    out = {}

    s = df[y]
    ov = data_overview(df)
    out["distribution"] = (
        f"The distribution is right-skewed (skewness {s.skew():.2f}): the mean ({s.mean():.0f}) is above the "
        f"median ({s.median():.0f}), and a few busy hours reach {s.max():,}. "
        f"{ov['zero_rental_hours']} hours have zero rentals (see chart 7). "
        f"The box plot flags {ov['outliers_iqr'][y]['count']} high values by the IQR rule "
        f"({ov['outliers_iqr'][y]['percent']}%), but they are genuine rush-hour peaks, so they were kept.")

    h = df.groupby("Hour")[y].mean()
    morning, peak, low = h.loc[6:10].idxmax(), h.idxmax(), h.idxmin()
    out["hour"] = (
        f"Demand shows a clear commuting pattern: a morning peak at {morning}:00 (about {h[morning]:.0f} bikes) "
        f"and the highest peak at {peak}:00 (about {h[peak]:.0f} bikes). The quietest hour is {low}:00 "
        f"(about {h[low]:.0f} bikes). Hour is therefore one of the strongest predictors, and its relationship "
        f"with demand is not a straight line.")

    se = df.groupby("Season")[y].mean()
    out["season"] = (
        f"{se.idxmax()} is the busiest season (average {se.max():.0f} bikes/hour) and {se.idxmin()} the quietest "
        f"({se.min():.0f}), i.e. {se.max() / se.min():.1f}x more demand in {se.idxmax()}. "
        f"Spring ({se['Spring']:.0f}) and Autumn ({se['Autumn']:.0f}) sit in between.")

    ct = df[y].corr(df["Temperature"])
    tb = df.groupby((df["Temperature"] // 2.5) * 2.5)[y].agg(["mean", "count"])
    tb = tb[tb["count"] >= 100]                      # ignore bins with very few hours
    hot, warm = df.loc[df["Temperature"] >= 30, y].mean(), df.loc[df["Temperature"].between(25, 30, inclusive="left"), y].mean()
    out["temperature"] = (
        f"Rentals rise with temperature (correlation {ct:.2f}). Average demand is only "
        f"{df.loc[df['Temperature'] <= 0, y].mean():.0f} bikes/hour at or below 0 C, but about "
        f"{tb['mean'].max():.0f} in the {tb['mean'].idxmax():.1f} to {tb['mean'].idxmax() + 2.5:.1f} C band. "
        f"Above 30 C demand is {'lower' if hot < warm else 'higher'} again ({hot:.0f} vs {warm:.0f} for 25-30 C), "
        f"so the relationship is not a straight line.")

    ch = df[y].corr(df["Humidity"])
    hb = df.groupby((df["Humidity"] // 5) * 5)[y].agg(["mean", "count"])
    hb = hb[hb["count"] >= 100]                      # ignore bins with very few hours
    wet = df["Humidity"] > 80
    out["humidity"] = (
        f"Humidity has a weak negative correlation with demand ({ch:.2f}). Among bins with at least 100 hours, "
        f"demand peaks at {hb['mean'].idxmax():.0f}-{hb['mean'].idxmax() + 5:.0f}% humidity (about "
        f"{hb['mean'].max():.0f} bikes) and falls to {df.loc[wet, y].mean():.0f} above 80% humidity. "
        f"Rain is far more common in those humid hours ({100 * (df.loc[wet, 'Rainfall'] > 0).mean():.0f}% of them "
        f"vs {100 * (df.loc[~wet, 'Rainfall'] > 0).mean():.1f}% of the others), which helps explain the drop.")

    hm = df.groupby("Holiday")[y].mean()
    out["holiday"] = (
        f"On holidays the average is {hm['Holiday']:.0f} bikes/hour versus {hm['No Holiday']:.0f} on normal days, "
        f"about {100 * (1 - hm['Holiday'] / hm['No Holiday']):.0f}% lower. This suggests many rentals are "
        f"commuting trips. Holidays are only {int((df['Holiday'] == 'Holiday').sum())} of "
        f"{len(df):,} hours, so treat this pattern with some caution.")

    fn = df.groupby("Functioning_Day")[y]
    out["functioning"] = (
        f"On non-functioning days ({int((df['Functioning_Day'] == 'No').sum())} hours) the system rented "
        f"{int(fn.max()['No'])} bikes - it is effectively closed. On functioning days the average is "
        f"{fn.mean()['Yes']:.0f}. This is a very strong rule that tree-based models can learn easily; "
        f"these rows were kept because they are valid observations.")

    corr = correlation_frame(df)[y].drop(y).sort_values(ascending=False)
    top = ", ".join(f"{k} ({v:.2f})" for k, v in corr.head(3).items())
    out["correlation"] = (
        f"Strongest positive correlations with demand: {top}. Strongest negative: {corr.index[-1]} "
        f"({corr.iloc[-1]:.2f}). Hour's correlation understates its importance because demand vs hour is a curve "
        f"with two peaks, not a straight line. Temperature and Dew_Point are highly correlated with each other "
        f"({df['Temperature'].corr(df['Dew_Point']):.2f}) - multicollinearity that matters for Linear "
        f"Regression but much less for tree models.")

    mm = monthly_means(df)
    out["monthly"] = (
        f"Demand is lowest in {mm.idxmin().strftime('%B %Y')} (about {mm.min():.0f} bikes/hour) and highest in "
        f"{mm.idxmax().strftime('%B %Y')} (about {mm.max():.0f}). It rises steadily from March, stays high through "
        f"summer and early autumn, and falls to its lowest levels in the winter months - a strong seasonal cycle. "
        f"The data covers only one year, so the model cannot learn year-to-year growth.")

    day_type = np.where(df["Weekend"] == 1, "Weekend", "Weekday")
    wd = df.groupby(day_type)[y].mean()
    hh = df.groupby([day_type, "Hour"])[y].mean()
    wk_peak, we_peak = hh["Weekday"].idxmax(), hh["Weekend"].idxmax()
    out["weekday_weekend"] = (
        f"Weekdays average {wd['Weekday']:.0f} bikes/hour and weekends {wd['Weekend']:.0f}. Weekdays have a sharp "
        f"morning rush (8:00 = {hh['Weekday', 8]:.0f}) and an evening peak at {wk_peak}:00 "
        f"({hh['Weekday', wk_peak]:.0f}). Weekends have almost no morning rush (8:00 = {hh['Weekend', 8]:.0f}); "
        f"demand builds gradually to a lower peak at {we_peak}:00 ({hh['Weekend', we_peak]:.0f}).")

    return [
        {"key": k, "title": t, "file": f"{k}.png", "observation": out[k]} for k, t, _ in CHARTS
    ]


# ================================================================== script entry
def main():
    matplotlib.use("Agg")
    _style()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    for key, title, fn in CHARTS:
        fig = fn(df)
        fig.savefig(VIZ_DIR / f"{key}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("saved", VIZ_DIR / f"{key}.png")
    (RESULTS_DIR / "eda_insights.json").write_text(json.dumps(compute_insights(df), indent=2))
    (RESULTS_DIR / "data_overview.json").write_text(json.dumps(data_overview(df), indent=2))
    print("saved eda_insights.json and data_overview.json")


if __name__ == "__main__":
    main()

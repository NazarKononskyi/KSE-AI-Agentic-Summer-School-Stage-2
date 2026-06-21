"""
visualization.py

Renders the artifacts computed in eda.py / forecasting.py to PNG files. Uses the
non-interactive 'Agg' backend so it runs headless (CI, servers, Codespaces) with no
display; every function saves a file and returns its path, and never calls plt.show().
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # must precede pyplot import; enables headless rendering
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="talk")
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _save(fig, outdir: str | Path, name: str) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


def plot_daily_series(daily: pd.Series, outdir, rolling: int = 7,
                      name: str = "01_daily_alerts.png") -> Path:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(daily.index, daily.values, lw=0.8, alpha=0.45, label="Daily")
    ax.plot(daily.index, daily.rolling(rolling, center=True).mean(),
            lw=2.2, color="crimson", label=f"{rolling}-day rolling mean")
    ax.set_title("Air-raid alert episodes per day (nationwide)")
    ax.set_xlabel("Date"); ax.set_ylabel("Episodes / day"); ax.legend()
    return _save(fig, outdir, name)


def plot_hour_dow_heatmap(matrix: pd.DataFrame, outdir,
                          name: str = "02_hour_dow_heatmap.png") -> Path:
    fig, ax = plt.subplots(figsize=(9, 9))
    sns.heatmap(matrix, cmap="rocket_r", ax=ax, cbar_kws={"label": "Episode count"})
    ax.set_title("When do alerts start? (Kyiv local time)")
    ax.set_xlabel("Day of week"); ax.set_ylabel("Hour of day")
    return _save(fig, outdir, name)


def plot_region_ranking(region_df: pd.DataFrame, outdir, top_n: int = 15,
                        name: str = "03_region_ranking.png") -> Path:
    top = region_df.head(top_n)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].barh(top.index[::-1], top["n_episodes"].values[::-1], color="steelblue")
    axes[0].set_title(f"Top {top_n} oblasts by episode count"); axes[0].set_xlabel("Episodes")
    axes[1].barh(top.index[::-1], top["total_alert_hours"].values[::-1], color="indianred")
    axes[1].set_title(f"Top {top_n} oblasts by total alert-hours"); axes[1].set_xlabel("Alert-hours")
    fig.tight_layout()
    return _save(fig, outdir, name)


def plot_duration_distribution(durations: pd.Series, outdir, clip_min: float = 240,
                               name: str = "04_duration_distribution.png") -> Path:
    """Histogram of finished-episode durations, clipped at clip_min minutes for
    readability (a long thin tail otherwise hides the bulk); the clip is annotated."""
    d = durations.clip(upper=clip_min)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.histplot(d, bins=60, ax=ax, color="slateblue")
    ax.axvline(durations.median(), color="crimson", ls="--",
               label=f"median {durations.median():.0f} min")
    ax.set_title(f"Alert-episode duration (clipped at {clip_min:.0f} min for display)")
    ax.set_xlabel("Duration (minutes)"); ax.set_ylabel("Episodes"); ax.legend()
    return _save(fig, outdir, name)


def plot_stl(stl_result, outdir, name: str = "05_stl_decomposition.png") -> Path:
    fig = stl_result.plot()
    fig.set_size_inches(14, 9)
    fig.suptitle("STL decomposition (weekly seasonality)", y=1.01)
    return _save(fig, outdir, name)


def plot_acf_pacf(series: pd.Series, outdir, lags: int = 40,
                  name: str = "06_acf_pacf.png") -> Path:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    plot_acf(series.dropna(), lags=lags, ax=axes[0])
    plot_pacf(series.dropna(), lags=lags, ax=axes[1], method="ywm")
    axes[0].set_title("Autocorrelation (ACF)"); axes[1].set_title("Partial autocorrelation (PACF)")
    fig.tight_layout()
    return _save(fig, outdir, name)


def plot_backtest(train: pd.Series, test: pd.Series, forecasts: dict, sarima_ci,
                  outdir, context_days: int = 90, name: str = "07_backtest_forecast.png") -> Path:
    """Actual vs each model over the held-out test window (with a tail of training
    context and the SARIMA 95% interval)."""
    lo, hi = sarima_ci
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(train.index[-context_days:], train.values[-context_days:],
            color="0.4", lw=1.2, label="Train (recent)")
    ax.plot(test.index, test.values, color="black", lw=2.4, label="Actual (test)")
    styles = {"naive": (":", "tab:green"), "seasonal_naive": ("--", "tab:orange"),
              "sarima": ("-", "tab:blue")}
    for model, fc in forecasts.items():
        ls, c = styles.get(model, ("-", None))
        ax.plot(fc.index, fc.values, ls, color=c, lw=2, label=model)
    ax.fill_between(lo.index, lo.values, hi.values, color="tab:blue", alpha=0.15,
                    label="SARIMA 95% PI")
    ax.set_title("Backtest: models vs. held-out actuals")
    ax.set_xlabel("Date"); ax.set_ylabel("Episodes / day"); ax.legend(ncol=2, fontsize=11)
    return _save(fig, outdir, name)


def plot_future_forecast(history: pd.Series, mean: pd.Series, lower: pd.Series,
                         upper: pd.Series, outdir, context_days: int = 120,
                         name: str = "08_future_forecast.png") -> Path:
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(history.index[-context_days:], history.values[-context_days:],
            color="0.3", lw=1.4, label="History")
    ax.plot(mean.index, mean.values, color="tab:blue", lw=2.4, label="Forecast")
    ax.fill_between(lower.index, lower.values, upper.values, color="tab:blue",
                    alpha=0.2, label="95% prediction interval")
    ax.axvline(history.index[-1], color="0.6", ls=":")
    ax.set_title(f"{len(mean)}-day ahead forecast")
    ax.set_xlabel("Date"); ax.set_ylabel("Episodes / day"); ax.legend()
    return _save(fig, outdir, name)

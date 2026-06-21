"""
eda.py

Exploratory analysis of the cleaned alert-episode DataFrame produced by
preprocessing.clean_and_build_episodes(). Every function here only *computes*
analytical tables/series and returns them; rendering lives in visualization.py.
Keeping compute and plotting separate means the numbers behind each figure are
independently inspectable and testable -- you can assert on a count without
needing a display.

INPUT (the "episodes" DataFrame, one row per oblast x continuous-risk-period):
    oblast, started_at_utc/kyiv, finished_at_utc/kyiv, duration_minutes
    (NaN when is_ongoing), is_ongoing, is_duration_estimated, n_source_records,
    source, and Kyiv-local calendar features: date, hour, day_of_week
    (Categorical Mon..Sun), week ("YYYY-Www"), month ("YYYY-MM"), year.

DURATION HANDLING: any duration-based aggregation drops ongoing episodes
(duration_minutes is NaN for them) and reports how many were dropped, rather
than silently treating an unfinished alert as zero-length. This mirrors the
contract documented in preprocessing.flag_ongoing_and_compute_durations().
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def alerts_per_day(ep: pd.DataFrame) -> pd.Series:
    """Episodes per Kyiv calendar day, reindexed to a gap-free daily range (missing
    days filled with 0 so the series is regular -- required for any time-series model)."""
    s = ep.groupby("date").size()
    s.index = pd.to_datetime(s.index)
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    s = s.reindex(full, fill_value=0)
    s.index.name = "date"
    return s.rename("n_alerts")


def alerts_per_week(ep: pd.DataFrame) -> pd.Series:
    """Episodes per ISO week (string index 'YYYY-Www', chronologically sortable)."""
    return ep.groupby("week").size().sort_index().rename("n_alerts")


def alerts_per_month(ep: pd.DataFrame) -> pd.Series:
    """Episodes per calendar month (string index 'YYYY-MM')."""
    return ep.groupby("month").size().sort_index().rename("n_alerts")


def hour_dow_matrix(ep: pd.DataFrame) -> pd.DataFrame:
    """24x7 matrix of episode *start* counts: rows = hour of day (Kyiv local, 0-23),
    columns = day of week (Mon..Sun). This is the data behind the activity heatmap;
    because hour/day_of_week were derived from Kyiv-local time in preprocessing, the
    pattern is not shifted by UTC offset or DST."""
    m = ep.pivot_table(
        index="hour", columns="day_of_week", values="oblast",
        aggfunc="count", observed=False, fill_value=0,
    )
    return m.reindex(index=range(24), columns=DAY_ORDER, fill_value=0)


def region_ranking(ep: pd.DataFrame) -> pd.DataFrame:
    """Per-oblast summary, sorted by episode count.

    Columns: n_episodes, total_alert_hours (sum of finished durations / 60, ongoing
    episodes excluded), mean_duration_min. Ongoing episodes still count toward
    n_episodes (their start is a real alert) but not toward duration sums.
    """
    counts = ep.groupby("oblast").size().rename("n_episodes")
    finished = ep.loc[~ep["is_ongoing"]].groupby("oblast")["duration_minutes"]
    alert_hours = (finished.sum() / 60.0).rename("total_alert_hours")
    mean_min = finished.mean().rename("mean_duration_min")
    out = pd.concat([counts, alert_hours, mean_min], axis=1)
    out["total_alert_hours"] = out["total_alert_hours"].fillna(0.0)
    n_drop = int(ep["is_ongoing"].sum())
    if n_drop:
        logger.info("region_ranking: %d ongoing episode(s) excluded from duration sums.", n_drop)
    return out.sort_values("n_episodes", ascending=False)


def duration_distribution(ep: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Return (finished-episode durations in minutes, summary-stats dict). Ongoing
    episodes are dropped and counted in the stats, never coerced to zero."""
    d = ep.loc[~ep["is_ongoing"], "duration_minutes"].dropna()
    stats = {
        "n_finished": int(d.size),
        "n_ongoing_excluded": int(ep["is_ongoing"].sum()),
        "median_min": float(d.median()),
        "mean_min": float(d.mean()),
        "p90_min": float(d.quantile(0.90)),
        "p99_min": float(d.quantile(0.99)),
        "max_min": float(d.max()),
    }
    return d, stats


def overall_summary(ep: pd.DataFrame) -> dict:
    """Headline facts used for the console summary and the README key-findings table."""
    per_day = alerts_per_day(ep)
    by_hour = ep.groupby("hour").size()
    by_dow = ep.groupby("day_of_week", observed=False).size()
    by_oblast = ep.groupby("oblast").size().sort_values(ascending=False)
    return {
        "n_episodes": int(len(ep)),
        "n_oblasts": int(ep["oblast"].nunique()),
        "date_min": ep["date"].min(),
        "date_max": ep["date"].max(),
        "pct_ongoing": round(100 * ep["is_ongoing"].mean(), 2),
        "pct_duration_estimated": round(100 * ep["is_duration_estimated"].mean(), 2),
        "mean_per_day": round(float(per_day.mean()), 1),
        "busiest_day": (per_day.idxmax().date(), int(per_day.max())),
        "busiest_hour": (int(by_hour.idxmax()), int(by_hour.max())),
        "busiest_dow": (str(by_dow.idxmax()), int(by_dow.max())),
        "top_oblast": (str(by_oblast.index[0]), int(by_oblast.iloc[0])),
    }


def run_eda(ep: pd.DataFrame) -> dict:
    """Compute every EDA artifact once and return them in a dict for plotting/printing."""
    durations, dur_stats = duration_distribution(ep)
    return {
        "summary": overall_summary(ep),
        "per_day": alerts_per_day(ep),
        "per_week": alerts_per_week(ep),
        "per_month": alerts_per_month(ep),
        "hour_dow": hour_dow_matrix(ep),
        "region_ranking": region_ranking(ep),
        "durations": durations,
        "duration_stats": dur_stats,
    }


def print_eda_summary(eda: dict) -> None:
    """Emit a short, human-readable interpretation of the computed numbers (the
    'briefly interpret each plot in words' deliverable)."""
    s, ds = eda["summary"], eda["duration_stats"]
    top = eda["region_ranking"].head(3)
    log = logger.info
    log("=" * 70)
    log("EDA SUMMARY")
    log("  Episodes: %s across %d oblasts, %s -> %s",
        f"{s['n_episodes']:,}", s["n_oblasts"], s["date_min"], s["date_max"])
    log("  Avg %.1f alert episodes/day nationwide; busiest day %s (%d episodes).",
        s["mean_per_day"], *s["busiest_day"])
    log("  Peak hour of day: %02d:00 Kyiv (%d episodes); peak weekday: %s (%d).",
        s["busiest_hour"][0], s["busiest_hour"][1], *s["busiest_dow"])
    log("  Most-alerted oblast: %s (%d episodes).", *s["top_oblast"])
    log("  Top 3 by episode count: %s.", ", ".join(top.index[:3]))
    log("  Duration (finished episodes, n=%s): median %.0f min, mean %.0f min, "
        "p99 %.0f min; %d ongoing excluded.",
        f"{ds['n_finished']:,}", ds["median_min"], ds["mean_min"], ds["p99_min"],
        ds["n_ongoing_excluded"])
    log("=" * 70)

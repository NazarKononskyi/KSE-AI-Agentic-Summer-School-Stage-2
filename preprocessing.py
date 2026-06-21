"""
preprocessing.py

Cleaning and feature engineering for the canonical alert DataFrame produced by
data_loader.py. Four jobs, in the order they must happen:

1. Convert timestamps to Europe/Kyiv local time -- BEFORE any hour-of-day or
   day-of-week feature is derived. Doing this in the wrong order is the single
   easiest way to silently corrupt every daily/hourly pattern in this project: Kyiv
   observes EET (UTC+2) in winter and EEST (UTC+3) in summer (standard EU DST rules),
   so "UTC hour + constant offset" is wrong for roughly half the year.

2. Make null end times an explicit, visible state (`is_ongoing`) rather than a silent
   NaN that quietly breaks duration math downstream.

3. THE UNIT OF ANALYSIS: merge_overlapping_alerts() collapses time-overlapping raw
   records within the same oblast into one "alert episode". This is the project's
   defined unit of analysis -- see its docstring for why this is necessary (not just a
   style choice) given how the official dataset's granularity changes over time.

4. Derive hour/day-of-week/week/month features from the now-correct Kyiv-local
   timestamps.
"""

from __future__ import annotations

import logging
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)

KYIV_TZ = ZoneInfo("Europe/Kyiv")

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def to_kyiv_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Kyiv-local versions of the UTC timestamp columns.

    Takes started_at_utc / finished_at_utc (must already be tz-aware UTC, as produced
    by data_loader.py) and adds started_at_kyiv / finished_at_kyiv. The UTC columns are
    kept too -- storing both, rather than converting in place, makes it impossible to
    accidentally lose track of which timezone a downstream column is in.

    Raises:
        ValueError: if the input timestamp columns aren't tz-aware. A naive timestamp
            has no defined instant in time, so "convert" would be guessing.
    """
    out = df.copy()
    for utc_col, kyiv_col in [
        ("started_at_utc", "started_at_kyiv"),
        ("finished_at_utc", "finished_at_kyiv"),
    ]:
        if out[utc_col].dt.tz is None:
            raise ValueError(
                f"{utc_col} is timezone-naive. Refusing to guess what timezone it's "
                "in -- localize it explicitly before calling to_kyiv_time()."
            )
        out[kyiv_col] = out[utc_col].dt.tz_convert(KYIV_TZ)
    return out


def deduplicate_raw_alerts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop exact duplicate raw records (same oblast, raion, level, start, and end time).

    This matters most for the "official" reference dataset, which -- verified by
    inspection, not assumed -- contains a large number of literal duplicate rows
    (roughly 84% of rows have at least one exact duplicate), almost certainly from how
    its publisher's pipeline re-appends data over time. Left in place, duplicates don't
    bias daily counts much on their own, but they roughly double the work the interval
    merge has to do and double-count n_source_records. This is intentionally a strict,
    conservative dedup (every key field must match) -- it will NOT collapse distinct
    raions that happen to share identical start/end timestamps; that's a separate,
    legitimate phenomenon handled by merge_overlapping_alerts().
    """
    dedup_cols = ["oblast", "raion", "level", "started_at_utc", "finished_at_utc", "source"]
    before = len(df)
    out = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
    after = len(out)
    if before != after:
        logger.warning(
            "deduplicate_raw_alerts: dropped %d exact duplicate row(s) out of %d (%.1f%%).",
            before - after,
            before,
            100 * (before - after) / before,
        )
    return out


def cap_outlier_durations(df: pd.DataFrame, max_hours: float = 24.0) -> pd.DataFrame:
    """
    Cap implausibly long single-record durations before any merge or duration math.

    Verified by inspection: a small number of raw records (well under 1%, concentrated
    in the official dataset) have durations of days to months -- e.g. one Kharkivska
    oblast record claims to run continuously for 604 days. A single oblast-level
    air-raid siren does not realistically stay active continuously for that long; this
    is a closure/data error upstream (the source likely never received or matched an
    "all clear" message), not a real event. Left unhandled, a single such record
    silently swallows every subsequent overlapping alert in that region into one fake
    multi-month "episode" via merge_overlapping_alerts(), corrupting everything
    downstream of it.

    This function does NOT drop the record (its start time is still a real, valid
    alert for count-based analysis). It truncates finished_at_utc to
    started_at_utc + max_hours and marks is_duration_estimated=True, so duration-based
    analyses (alert-hours ranking, mean duration) can see and, if desired, filter on
    that flag.

    Args:
        max_hours: cap threshold. Default 24h was chosen by inspecting the actual
            duration distribution (see EDA notebook/output): >99.5% of records in both
            datasets are well under this; raising it would let more multi-day "ghost"
            durations through, lowering it risks truncating genuine sustained
            multi-wave attacks. Documented choice, not a magic number -- adjust if you
            disagree after looking at the distribution yourself.
    """
    out = df.copy()
    cap = pd.Timedelta(hours=max_hours)
    too_long = out["finished_at_utc"].notna() & (
        (out["finished_at_utc"] - out["started_at_utc"]) > cap
    )
    n = int(too_long.sum())
    if n:
        logger.warning(
            "cap_outlier_durations: %d/%d raw record(s) (%.3f%%) exceeded %sh and were "
            "capped; is_duration_estimated set True for those rows.",
            n,
            len(out),
            100 * n / len(out),
            max_hours,
        )
        out.loc[too_long, "finished_at_utc"] = out.loc[too_long, "started_at_utc"] + cap
        out.loc[too_long, "is_duration_estimated"] = True
    return out


def flag_ongoing_and_compute_durations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Make missing end times explicit and compute alert duration in minutes.

    Adds:
        is_ongoing: bool, True when finished_at_utc is null (alert had not ended as of
            the data snapshot, or its end was never recorded by the source).
        duration_minutes: float, NaN when is_ongoing is True. We deliberately do NOT
            fill this with e.g. "time until snapshot" or a placeholder, because that
            would invent data. Any aggregation that needs a duration (e.g. mean alert
            length, alert-hours ranking) must decide explicitly how to treat NaNs --
            eda.py drops them and reports how many were dropped, rather than silently
            treating them as zero-length.

    Also logs (does not silently drop) any row where finished_at_utc < started_at_utc,
    since that indicates a source data error, not a valid short alert.
    """
    out = df.copy()
    out["is_ongoing"] = out["finished_at_utc"].isna()

    bad_order = out["finished_at_utc"].notna() & (
        out["finished_at_utc"] < out["started_at_utc"]
    )
    n_bad = int(bad_order.sum())
    if n_bad:
        logger.warning(
            "%d row(s) have finished_at before started_at -- treating their duration "
            "as missing rather than negative. Inspect these if the count is large.",
            n_bad,
        )
        out.loc[bad_order, "finished_at_utc"] = pd.NaT
        out.loc[bad_order, "is_ongoing"] = True

    out["duration_minutes"] = (
        out["finished_at_utc"] - out["started_at_utc"]
    ).dt.total_seconds() / 60.0
    return out


def merge_overlapping_alerts(
    df: pd.DataFrame,
    group_col: str = "oblast",
    gap_tolerance: pd.Timedelta = pd.Timedelta(0),
) -> pd.DataFrame:
    """
    Collapse time-overlapping (or back-to-back) raw alert records within the same
    group into single "episodes". THIS FUNCTION DEFINES THE PROJECT'S UNIT OF
    ANALYSIS: one output row = one (oblast, continuous-risk-period) episode.

    Why this is necessary, not just tidy:
    The official reference dataset reports at oblast level until ~Dec 2025, then
    mostly at raion (district) level. A single real-world alert covering an entire
    oblast can therefore appear as one row before that date and as five-to-fifteen
    simultaneous raion-level rows after it. Counting raw rows per oblast per day would
    make late-2025-onward alert counts look artificially inflated relative to earlier
    periods -- not because the war intensified, but because the reporting granularity
    changed. Merging same-oblast rows whose time intervals overlap (or touch) collapses
    those simultaneous raion-level rows back into one episode, which is what actually
    happened from a "was this oblast under alert" point of view. The same logic also
    fixes ordinary duplicate/overlapping reports in the volunteer dataset.

    Args:
        df: output of flag_ongoing_and_compute_durations() (needs started_at_utc,
            finished_at_utc, is_ongoing, is_duration_estimated).
        group_col: column defining "same region" for merge purposes. Default "oblast"
            matches this project's chosen unit of analysis (regional, not national).
        gap_tolerance: intervals separated by less than this are still merged. Default
            0 (only merge truly overlapping or exactly touching intervals) is the
            conservative choice -- it never conflates two genuinely separate alerts
            that happen to be close together. Raise it if you want to treat rapid
            re-triggers as one continuous episode instead.

    Returns:
        DataFrame with one row per episode: group_col, started_at_utc, finished_at_utc,
        is_ongoing, is_duration_estimated (True if ANY merged record was estimated --
        the merged endpoint inherits that record's uncertainty), n_source_records
        (how many raw rows were merged into this episode -- useful for auditing), and
        source (unique source(s) contributing, comma-joined if more than one).
    """
    required = {"started_at_utc", "finished_at_utc", "is_ongoing", "is_duration_estimated"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"merge_overlapping_alerts expects columns {missing} -- "
            "run flag_ongoing_and_compute_durations() first."
        )

    # Use a sentinel far-future timestamp to compare ongoing (NaT-end) intervals --
    # an open alert should "swallow" any later overlapping interval in the same group,
    # since we know the oblast was at risk continuously from its start through at
    # least the next reported alert. We restore NaT for any episode that's still
    # actually open once merging is done.
    SENTINEL_END = pd.Timestamp.max.tz_localize("UTC")

    work = df.sort_values([group_col, "started_at_utc"]).reset_index(drop=True)
    # NB: itertuples() renames any column starting with "_" to a positional name, so
    # this helper column deliberately does NOT start with an underscore.
    work["eff_end"] = work["finished_at_utc"].fillna(SENTINEL_END)

    episodes: list[dict] = []
    for _, group in work.groupby(group_col, sort=False):
        cur_start = cur_end = None
        cur_is_ongoing = False
        cur_is_estimated = False
        cur_n = 0
        cur_sources: set[str] = set()

        def _flush() -> None:
            if cur_start is None:
                return
            episodes.append(
                {
                    group_col: group_name,
                    "started_at_utc": cur_start,
                    "finished_at_utc": pd.NaT if cur_is_ongoing else cur_end,
                    "is_ongoing": cur_is_ongoing,
                    "is_duration_estimated": cur_is_estimated,
                    "n_source_records": cur_n,
                    "source": ",".join(sorted(cur_sources)),
                }
            )

        group_name = group[group_col].iloc[0]
        for row in group.itertuples(index=False):
            row_start = row.started_at_utc
            row_eff_end = row.eff_end
            row_end = row.finished_at_utc
            row_ongoing = row.is_ongoing
            row_estimated = row.is_duration_estimated
            row_source = getattr(row, "source", "unknown")

            if cur_start is None:
                cur_start, cur_end = row_start, row_eff_end
                cur_is_ongoing, cur_is_estimated = row_ongoing, row_estimated
                cur_n, cur_sources = 1, {row_source}
                continue

            if row_start <= cur_end + gap_tolerance:
                # Overlaps (or touches within tolerance) the current episode: extend it.
                if row_eff_end > cur_end:
                    cur_end = row_eff_end
                cur_is_ongoing = cur_is_ongoing or row_ongoing
                cur_is_estimated = cur_is_estimated or row_estimated
                cur_n += 1
                cur_sources.add(row_source)
            else:
                _flush()
                cur_start, cur_end = row_start, row_eff_end
                cur_is_ongoing, cur_is_estimated = row_ongoing, row_estimated
                cur_n, cur_sources = 1, {row_source}
        _flush()

    result = pd.DataFrame(episodes)
    n_before, n_after = len(df), len(result)
    logger.info(
        "merge_overlapping_alerts: %d raw records -> %d episodes (%.1f%% reduction)",
        n_before,
        n_after,
        100 * (1 - n_after / n_before) if n_before else 0.0,
    )
    return result


def add_time_features(df: pd.DataFrame, timestamp_col: str = "started_at_kyiv") -> pd.DataFrame:
    """
    Derive calendar/time-of-day features from a Kyiv-local timestamp column.

    Adds: date (Kyiv calendar date), hour (0-23, Kyiv local), day_of_week (Monday..
    Sunday, Kyiv local), week (ISO year-week string, e.g. "2024-W17"), month
    ("2024-04" string), year.

    Args:
        timestamp_col: must be a tz-aware column already in Europe/Kyiv (i.e. produced
            by to_kyiv_time()). Using started_at_utc here by mistake would silently
            shift every hour-of-day and, near midnight, some day-of-week values too --
            exactly the bug this project was designed to avoid.
    """
    if str(df[timestamp_col].dt.tz) != str(KYIV_TZ):
        raise ValueError(
            f"{timestamp_col} is not in Europe/Kyiv (found tz={df[timestamp_col].dt.tz}). "
            "Call to_kyiv_time() first -- deriving hour/day-of-week from any other "
            "timezone will produce wrong daily patterns."
        )
    out = df.copy()
    ts = out[timestamp_col]
    out["date"] = ts.dt.date
    out["hour"] = ts.dt.hour
    out["day_of_week"] = pd.Categorical(
        ts.dt.day_name(), categories=DAY_ORDER, ordered=True
    )
    out["week"] = ts.dt.strftime("%G-W%V")
    out["month"] = ts.dt.strftime("%Y-%m")
    out["year"] = ts.dt.year
    return out


def clean_and_build_episodes(
    raw_df: pd.DataFrame,
    group_col: str = "oblast",
    gap_tolerance: pd.Timedelta = pd.Timedelta(0),
    max_duration_hours: float = 24.0,
) -> pd.DataFrame:
    """
    Full cleaning pipeline, in the order that matters:
      1. deduplicate_raw_alerts -- drop exact duplicate rows.
      2. cap_outlier_durations -- neutralize pathological single-record durations
         BEFORE they can corrupt the interval merge (must happen before step 3).
      3. flag_ongoing_and_compute_durations -- explicit null/duration handling.
      4. merge_overlapping_alerts -- collapse into episodes (the unit of analysis).
      5. to_kyiv_time -- convert timestamps to Europe/Kyiv.
      6. add_time_features -- derive hour/day-of-week/etc. from the Kyiv-local time.

    Args:
        raw_df: canonical-schema output of data_loader.py (load_local_csv, etc.).

    Returns:
        One row per (oblast, episode), with both UTC and Kyiv-local timestamps,
        duration_minutes, is_ongoing, is_duration_estimated, n_source_records, and the
        calendar features from add_time_features().
    """
    df = deduplicate_raw_alerts(raw_df)
    df = cap_outlier_durations(df, max_hours=max_duration_hours)
    df = flag_ongoing_and_compute_durations(df)
    df = merge_overlapping_alerts(df, group_col=group_col, gap_tolerance=gap_tolerance)
    # Recompute duration_minutes post-merge: an episode's true duration is its merged
    # span, not any individual source record's duration.
    df["duration_minutes"] = (
        df["finished_at_utc"] - df["started_at_utc"]
    ).dt.total_seconds() / 60.0
    df = to_kyiv_time(df)
    df = add_time_features(df, timestamp_col="started_at_kyiv")
    return df

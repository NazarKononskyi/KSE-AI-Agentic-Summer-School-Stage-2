"""
data_loader.py

Loads Ukrainian air-raid alert records from a local CSV, or (optionally) live from the
alerts.in.ua REST API, and normalizes both into one CANONICAL SCHEMA so the rest of the
pipeline never has to know which source a row came from.

WHY TWO LOCAL CSV SCHEMAS EXIST
--------------------------------
This project ships with two real, historical reference datasets (see README "Data"
section for provenance and license): a volunteer-maintained one and a government-channel
-sourced "official" one. They have different raw columns, so this module provides one
loader per source plus a single auto-detecting entry point, `load_local_csv`.

CANONICAL SCHEMA (one row = one *raw reported* alert, BEFORE interval merging in
preprocessing.py):

    oblast                  str    Ukrainian oblast / region name (English transliteration)
    raion                   str | None   Sub-oblast district, only when the source reports
                                          at that granularity
    level                   str    "oblast" | "raion" | "hromada"
    alert_type              str    Always "air_raid" for the bundled datasets (see
                                    ADAPTATION NOTE below)
    started_at_utc          pandas.Timestamp, tz=UTC
    finished_at_utc         pandas.Timestamp, tz=UTC, or NaT if the alert was still
                             ongoing / its end was never recorded
    is_duration_estimated   bool   True if the source flagged finished_at as inferred
                                    rather than observed
    source                  str    "volunteer" | "official" | "api"

ADAPTATION NOTE (the task brief assumed the live alerts.in.ua schema; the bundled
historical CSVs are a narrower republication of it):
    The live API additionally returns `id`, `location_uid`, `notes`, and covers five
    alert types (air_raid, artillery_shelling, urban_fights, chemical, nuclear). The two
    reference CSVs are siren-specific (air_raid only) and don't carry those fields, so
    this loader sets `alert_type="air_raid"` as a constant for them rather than
    fabricating values. `fetch_from_alerts_in_ua` (live path) preserves the real
    alert_type and calculated/`is_duration_estimated` fields from the API.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

CANONICAL_COLUMNS = [
    "oblast",
    "raion",
    "level",
    "alert_type",
    "started_at_utc",
    "finished_at_utc",
    "is_duration_estimated",
    "source",
]

# Public, MIT-licensed, no-token-required reference datasets. See README for details.
# https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset
_REPO_RAW_BASE = (
    "https://raw.githubusercontent.com/Vadimkin/"
    "ukrainian-air-raid-sirens-dataset/main/datasets"
)
VOLUNTEER_DATA_URL = f"{_REPO_RAW_BASE}/volunteer_data_en.csv"
OFFICIAL_DATA_URL = f"{_REPO_RAW_BASE}/official_data_en.csv"

ALERTS_IN_UA_BASE_URL = "https://api.alerts.in.ua/v1"

# oblast (English name, matches the `oblast` values used throughout this project) ->
# alerts.in.ua location_uid. Source: "Location UID" table at https://devs.alerts.in.ua/
# Crimea (ARC) and Sevastopol are intentionally absent: alerts.in.ua does not track
# normal siren activity there (see README limitations).
OBLAST_UID_MAP: dict[str, int] = {
    "Khmelnytska oblast": 3,
    "Vinnytska oblast": 4,
    "Rivnenska oblast": 5,
    "Volynska oblast": 8,
    "Dnipropetrovska oblast": 9,
    "Zhytomyrska oblast": 10,
    "Zakarpatska oblast": 11,
    "Zaporizka oblast": 12,
    "Ivano-Frankivska oblast": 13,
    "Kyivska oblast": 14,
    "Kirovohradska oblast": 15,
    "Luhanska oblast": 16,
    "Mykolaivska oblast": 17,
    "Odeska oblast": 18,
    "Poltavska oblast": 19,
    "Sumska oblast": 20,
    "Ternopilska oblast": 21,
    "Kharkivska oblast": 22,
    "Khersonska oblast": 23,
    "Cherkaska oblast": 24,
    "Chernihivska oblast": 25,
    "Chernivetska oblast": 26,
    "Lvivska oblast": 27,
    "Donetska oblast": 28,
    "Kyiv City": 31,
}


class AlertsInUaError(RuntimeError):
    """Raised when the alerts.in.ua API returns an error response."""


def _empty_canonical_df() -> pd.DataFrame:
    return pd.DataFrame(columns=CANONICAL_COLUMNS)


def load_volunteer_csv(path: str | Path) -> pd.DataFrame:
    """
    Load the "volunteer" (eTryvoga-channel-sourced) alert history CSV and normalize it
    to the canonical schema.

    Expected raw columns: region, started_at, finished_at, naive
    This source is oblast-level for its *entire* history (2022-02-25 -> present), which
    is exactly why it's the project's primary/default dataset: the unit of analysis
    (one oblast = one region) never changes over time. See preprocessing.py for why
    that consistency matters.

    Raises:
        ValueError: if expected columns are missing (fail loudly rather than silently
            producing a half-empty canonical frame).
    """
    path = Path(path)
    df = pd.read_csv(path, dtype=str)
    expected = {"region", "started_at", "finished_at", "naive"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Volunteer CSV {path} is missing expected columns: {missing}")

    out = pd.DataFrame(
        {
            "oblast": df["region"],
            "raion": pd.Series([None] * len(df), dtype="object"),
            "level": "oblast",
            "alert_type": "air_raid",
            "started_at_utc": pd.to_datetime(df["started_at"], utc=True, errors="coerce"),
            "finished_at_utc": pd.to_datetime(df["finished_at"], utc=True, errors="coerce"),
            "is_duration_estimated": df["naive"].str.strip().str.lower().eq("true"),
            "source": "volunteer",
        }
    )
    return out[CANONICAL_COLUMNS]


def load_official_csv(path: str | Path) -> pd.DataFrame:
    """
    Load the "official" (government-channel-sourced) alert history CSV and normalize it
    to the canonical schema.

    Expected raw columns: oblast, raion, hromada, level, started_at, finished_at, source

    IMPORTANT METHODOLOGY NOTE: this source reports at oblast level until ~December
    2025, then mostly at raion (district) level -- a real change made by the people who
    publish this data, not an artifact of our processing. The `oblast` column stays
    populated at every granularity, so it remains a usable, consistent grouping key.
    Naively counting *rows* per oblast per day would inflate post-Dec-2025 counts
    (one physical event can fan out into several simultaneous raion-level rows).
    preprocessing.merge_overlapping_alerts() fixes this by collapsing time-overlapping
    rows within the same oblast back into one episode -- see that module's docstring.

    This source does not flag whether finished_at is observed or estimated (unlike the
    volunteer source's `naive` column), so is_duration_estimated is set to False for
    every row here. That's a documented assumption, not a verified per-record fact --
    see README limitations.
    """
    path = Path(path)
    df = pd.read_csv(path, dtype=str)
    expected = {"oblast", "raion", "hromada", "level", "started_at", "finished_at", "source"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Official CSV {path} is missing expected columns: {missing}")

    out = pd.DataFrame(
        {
            "oblast": df["oblast"],
            "raion": df["raion"],
            "level": df["level"],
            "alert_type": "air_raid",
            "started_at_utc": pd.to_datetime(df["started_at"], utc=True, errors="coerce"),
            "finished_at_utc": pd.to_datetime(df["finished_at"], utc=True, errors="coerce"),
            "is_duration_estimated": False,
            "source": "official",
        }
    )
    return out[CANONICAL_COLUMNS]


def load_local_csv(
    path: str | Path, source: Literal["volunteer", "official", "auto"] = "auto"
) -> pd.DataFrame:
    """
    Single entry point for loading any local CSV this project understands, with
    schema auto-detection from the header row.

    Args:
        path: path to a local CSV file.
        source: "volunteer", "official", or "auto" (default) to detect from columns.

    Returns:
        A DataFrame in the canonical schema (see module docstring).

    If your CSV has a different schema entirely (e.g. a direct alerts.in.ua API dump),
    this is the function to extend -- add a `load_<your_source>_csv` following the same
    pattern and register it here.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    if source == "auto":
        header = list(pd.read_csv(path, nrows=0).columns)
        if "region" in header and "naive" in header:
            source = "volunteer"
        elif "oblast" in header and "level" in header:
            source = "official"
        else:
            raise ValueError(
                f"Could not auto-detect schema for {path} from columns {header}. "
                "Pass source='volunteer' or source='official' explicitly, or extend "
                "data_loader.py if this is a genuinely different schema."
            )
        logger.info("Auto-detected schema for %s as '%s'", path, source)

    if source == "volunteer":
        return load_volunteer_csv(path)
    if source == "official":
        return load_official_csv(path)
    raise ValueError(f"Unknown source: {source!r}")


def download_reference_dataset(
    which: Literal["volunteer", "official"], dest_path: str | Path
) -> Path:
    """
    Download the full historical reference CSV from its public GitHub source.

    No API token is required -- this is a public, MIT-licensed file, not the live
    alerts.in.ua API. This exists purely for reproducibility: the project ships with a
    full copy of the (smaller) volunteer dataset already in data/, but the larger
    official dataset is fetched on demand to keep the repo lean. See README "Setup".

    Args:
        which: "volunteer" or "official".
        dest_path: where to save the downloaded CSV.

    Returns:
        The path the file was saved to.
    """
    url = VOLUNTEER_DATA_URL if which == "volunteer" else OFFICIAL_DATA_URL
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s dataset from %s", which, url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest_path.write_bytes(response.content)
    logger.info(
        "Saved %s (%.1f MB) to %s", which, len(response.content) / 1e6, dest_path
    )
    return dest_path


def fetch_from_alerts_in_ua(
    token: Optional[str] = None,
    period: str = "month_ago",
    oblasts: Optional[list[str]] = None,
    request_delay_seconds: float = 31.0,
) -> pd.DataFrame:
    """
    Fetch alert history LIVE from the alerts.in.ua REST API and normalize it to the
    canonical schema. OPTIONAL: the pipeline never requires this -- it exists so the
    project can be pointed at fresh data later without redesigning anything.

    Auth: the token is read from the ALERTS_IN_UA_TOKEN environment variable by
    default. NEVER hardcode it. Request a free, non-commercial token at
    https://alerts.in.ua/api-request.

    Rate limit (per the official docs at https://devs.alerts.in.ua/): the history
    endpoint `/v1/regions/{uid}/alerts/{period}.json` is capped at 2 requests/minute,
    much stricter than other alerts.in.ua endpoints. With the default
    request_delay_seconds=31, fetching all 25 oblasts takes roughly 13 minutes.
    Lowering this risks a 429 and a possible token block -- the docs warn that
    "anomalous" request volume can get a token blocked entirely.

    Args:
        token: API token. Defaults to os.environ["ALERTS_IN_UA_TOKEN"].
        period: history window. The only documented value is "month_ago".
        oblasts: oblast names to fetch (must be keys of OBLAST_UID_MAP). Defaults to
            all 25.
        request_delay_seconds: pause between requests to respect the rate limit.

    Returns:
        A DataFrame in the canonical schema, source="api".

    Raises:
        ValueError: no token available.
        AlertsInUaError: the API returned 401 (bad token) or 429 (rate limited).
    """
    token = token or os.environ.get("ALERTS_IN_UA_TOKEN")
    if not token:
        raise ValueError(
            "No API token found. Set the ALERTS_IN_UA_TOKEN environment variable "
            "(copy .env.example to .env and fill it in) or pass token= explicitly. "
            "Never hardcode a token in source code."
        )

    oblasts = oblasts or list(OBLAST_UID_MAP.keys())
    unknown = set(oblasts) - set(OBLAST_UID_MAP)
    if unknown:
        raise ValueError(f"Unknown oblast name(s), not in OBLAST_UID_MAP: {unknown}")

    records: list[dict] = []
    for i, oblast_name in enumerate(oblasts):
        uid = OBLAST_UID_MAP[oblast_name]
        url = f"{ALERTS_IN_UA_BASE_URL}/regions/{uid}/alerts/{period}.json"
        response = requests.get(
            url, headers={"Authorization": f"Bearer {token}"}, timeout=30
        )
        if response.status_code == 401:
            raise AlertsInUaError("Unauthorized (401) -- check ALERTS_IN_UA_TOKEN.")
        if response.status_code == 429:
            raise AlertsInUaError(
                "Rate limited (429) -- increase request_delay_seconds and retry later."
            )
        response.raise_for_status()
        payload = response.json()

        for alert in payload.get("alerts", []):
            records.append(
                {
                    "oblast": oblast_name,
                    "raion": alert.get("location_raion"),
                    "level": alert.get("location_type", "oblast"),
                    "alert_type": alert.get("alert_type", "air_raid"),
                    "started_at_utc": pd.to_datetime(
                        alert["started_at"], utc=True, errors="coerce"
                    ),
                    "finished_at_utc": pd.to_datetime(
                        alert.get("finished_at"), utc=True, errors="coerce"
                    ),
                    # `calculated=True` means the API predicted/estimated the end time
                    # rather than observing it -- see devs.alerts.in.ua Alert model.
                    "is_duration_estimated": bool(alert.get("calculated", False)),
                    "source": "api",
                }
            )

        logger.info(
            "Fetched %d alerts for %s (%d/%d)",
            len(payload.get("alerts", [])),
            oblast_name,
            i + 1,
            len(oblasts),
        )
        if i < len(oblasts) - 1:
            time.sleep(request_delay_seconds)

    if not records:
        return _empty_canonical_df()
    return pd.DataFrame.from_records(records)[CANONICAL_COLUMNS]


def _normalize_active_payload(payload: dict) -> pd.DataFrame:
    """
    Normalize an alerts.in.ua /v1/alerts/active.json response to the canonical schema.

    Active alerts are by definition ongoing: finished_at is null, so each row comes back
    with a NaT end (downstream is_ongoing=True). NOTE: the API returns location names in
    its own form (typically Ukrainian), which will NOT match the English oblast names
    used by the bundled CSVs -- this snapshot is intended for real-time monitoring, not
    for joining with the historical datasets.
    """
    records: list[dict] = []
    for a in payload.get("alerts", []):
        records.append(
            {
                "oblast": a.get("location_oblast") or a.get("location_title"),
                "raion": a.get("location_raion"),
                "level": a.get("location_type", "oblast"),
                "alert_type": a.get("alert_type", "air_raid"),
                "started_at_utc": pd.to_datetime(a.get("started_at"), utc=True, errors="coerce"),
                "finished_at_utc": pd.to_datetime(a.get("finished_at"), utc=True, errors="coerce"),
                "is_duration_estimated": bool(a.get("calculated", False)),
                "source": "api",
            }
        )
    if not records:
        return _empty_canonical_df()
    return pd.DataFrame.from_records(records)[CANONICAL_COLUMNS]


def fetch_active_alerts(token: Optional[str] = None, timeout: float = 30.0) -> pd.DataFrame:
    """
    Fetch CURRENTLY ACTIVE alerts nationwide from alerts.in.ua in a single request.

    Endpoint: GET /v1/alerts/active.json . Unlike fetch_from_alerts_in_ua() (which pulls
    per-oblast *history*), this returns only what is active *right now* -- a real-time
    snapshot, not a time series. Useful for live monitoring or for appending to your own
    log over time; it is NOT a substitute for the historical CSV the analysis needs.

    Auth: the token is read from the ALERTS_IN_UA_TOKEN environment variable by default
    (copy .env.example to .env and fill it in -- never hardcode it). It is sent in the
    Authorization header rather than the URL query string so it does not leak into logs
    or error messages. (alerts.in.ua also accepts `?token=...`, but the header is safer.)

    Raises:
        ValueError: no token available.
        AlertsInUaError: the API returned 401 (bad token) or 429 (rate limited).
    """
    token = token or os.environ.get("ALERTS_IN_UA_TOKEN")
    if not token:
        raise ValueError(
            "No API token found. Set the ALERTS_IN_UA_TOKEN environment variable "
            "(copy .env.example to .env and fill it in) or pass token= explicitly. "
            "Never hardcode a token in source code."
        )

    url = f"{ALERTS_IN_UA_BASE_URL}/alerts/active.json"
    response = requests.get(
        url, headers={"Authorization": f"Bearer {token}"}, timeout=timeout
    )
    if response.status_code == 401:
        raise AlertsInUaError("Unauthorized (401) -- check ALERTS_IN_UA_TOKEN.")
    if response.status_code == 429:
        raise AlertsInUaError("Rate limited (429) -- retry later.")
    response.raise_for_status()

    df = _normalize_active_payload(response.json())
    logger.info("Fetched %d active alert(s) from alerts.in.ua.", len(df))
    return df

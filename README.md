# Ukrainian Air-Raid Alerts — Time Series Analysis

![CI](https://github.com/<YOUR_USERNAME>/<YOUR_REPO>/actions/workflows/ci.yml/badge.svg)

A small, reproducible Python project that analyses the timing and regional structure of
air-raid alerts ("повітряна тривога") in Ukraine, and forecasts national daily alert
activity. The goal is **civilian and analytical** — understanding *when* and *where*
alerts cluster to support preparedness and situational awareness.

> **Ethics note.** Every row in this dataset is a moment when people in a Ukrainian
> region were told to take shelter. An alert is a precaution, not a confirmed attack,
> and this project deliberately measures sirens — not strikes, casualties, or damage.
> The analysis is framed for protection and understanding, and the limitations section
> is treated as a first-class part of the work, not a footnote.

---

## What this pipeline does

`python main.py` runs the whole thing end-to-end from a local CSV (no API token
required) and writes every figure to `outputs/figures/`:

1. **Load** alert records and normalise them to one canonical schema (`data_loader.py`).
2. **Clean & build episodes** (`preprocessing.py`), in an order that matters:
   convert timestamps to **Europe/Kyiv** *before* deriving any hour/day feature
   (avoiding the silent DST bug that corrupts daily patterns), make missing end-times
   an explicit `is_ongoing` state, cap pathological multi-day durations, and **merge
   time-overlapping records within an oblast into one "episode"** — the project's
   defined unit of analysis.
3. **EDA** (`eda.py`): alerts per day/week/month, an hour-of-day × day-of-week
   heatmap, per-oblast rankings by count and alert-hours, and a duration distribution.
4. **Time-series modelling** (`forecasting.py`): aggregate to a regular daily
   series, run STL decomposition and an ADF stationarity test, then forecast with a
   **time-based** train/test split — establishing naive and seasonal-naive **baselines
   first** and only then fitting a SARIMA model, comparing all three honestly.
5. **Visualise** (`visualization.py`): all of the above, headless (Agg backend).

## Project structure

```
.
├── main.py                  # end-to-end pipeline runner
├── requirements.txt         # pinned dependencies
├── .gitignore
├── .env.example             # template for the optional API token (.env is gitignored)
├── data_loader.py           # load local CSV / official CSV / optional live API
├── preprocessing.py         # cleaning, Kyiv-time, episode merging, features
├── eda.py                   # exploratory analysis (computation only)
├── forecasting.py           # series construction, STL/ADF, baselines, SARIMA
├── visualization.py         # all plotting
├── .github/workflows/ci.yml # CI: installs deps and runs the pipeline on every push
├── .devcontainer/           # Codespaces: auto-installs requirements on creation
├── data/
│   ├── sample_alerts.csv    # bundled volunteer dataset (committed; see "Data")
│   └── README.md            # data provenance
└── outputs/figures/         # generated PNGs (regenerate via `python main.py`)
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running it

```bash
python main.py                                 # defaults: data/sample_alerts.csv
python main.py --target alert_minutes          # forecast alert-minutes instead of counts
python main.py --test-days 30 --horizon 14     # tune backtest window / forecast horizon
python main.py --data data/alerts_official_full.csv   # use the official dataset
```

Optional live data (needs a free token, see `.env.example`):

```bash
cp .env.example .env && echo "ALERTS_IN_UA_TOKEN=..." >> .env
python main.py --fetch
```

## Key findings

*(Computed on the bundled volunteer dataset, 2022-02-25 → 2026-06-21, 101,448 episodes
across 25 oblasts. Re-running regenerates these numbers and the figures.)*

- **When.** Alerts are lowest in the early morning (≈05:00–08:00 Kyiv) and peak around
  midday (≈12:00). The weekday effect is mild (Thursday slightly highest) — there is a
  *pattern*, but not a strong, schedule-like weekly cycle.
- **Where.** The most-alerted oblasts are front-line / border regions —
  **Dnipropetrovska**, **Kharkivska**, **Zaporizka** — consistent with their proximity
  to active fighting.
- **Duration.** Median episode length is **31 minutes** (mean 50; p99 ≈ 4.5 hours).
  Nine records with implausible multi-day durations were capped at 24h before merging.
- **Trend.** Daily activity rose substantially over the war: the overall mean is ~64
  episodes/day, but recent (2026) activity runs around 100+/day.
- **Stationarity.** The daily series is **non-stationary** (ADF p ≈ 0.13), so models
  difference it (d = 1).
- **Forecasting — the honest headline.** On a 30-day held-out backtest of daily episode
  counts (RMSE, lower is better):

  | Model | MAE | RMSE | MAPE |
  |---|---|---|---|
  | SARIMA(1,1,2)(1,1,1,7) | 17.3 | **21.5** | 17.6% |
  | Naive (last value) | 17.5 | 21.97 | 17.2% |
  | Seasonal-naive (weekly) | 28.9 | 36.7 | 30.8% |

  SARIMA is the best model, but it only **marginally** beats the plain naive baseline
  (~2% RMSE) and **clearly** beats the *seasonal*-naive one. The takeaway is reported
  rather than hidden: **weekly seasonality is a weak, unreliable predictor of raw daily
  alert counts**, so the series is dominated by its recent level (high persistence) plus
  large day-to-day noise. The wide 95% prediction interval in
  `07_backtest_forecast.png` reflects that genuine uncertainty honestly.

| Figure | File |
|---|---|
| Daily episodes + rolling mean | `outputs/figures/01_daily_alerts.png` |
| Hour × day-of-week heatmap | `outputs/figures/02_hour_dow_heatmap.png` |
| Oblast rankings | `outputs/figures/03_region_ranking.png` |
| Duration distribution | `outputs/figures/04_duration_distribution.png` |
| STL decomposition | `outputs/figures/05_stl_decomposition.png` |
| ACF / PACF | `outputs/figures/06_acf_pacf.png` |
| Backtest vs. baselines | `outputs/figures/07_backtest_forecast.png` |
| 14-day forecast | `outputs/figures/08_future_forecast.png` |

---

# Data

## `sample_alerts.csv` (bundled, committed to the repo)

The full **volunteer** alert-history dataset (~101k rows, 2022-02-25 -> present),
republished under MIT license by [Vadym Klymenko / `ukrainian-air-raid-sirens-dataset`](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset),
originally compiled from the [eTryvoga](https://app.etryvoga.com) volunteer-monitoring
Telegram channel.

This is the project's **primary** dataset: it's oblast-level (one consistent unit of
analysis) for its entire history, which the "official" dataset below is not (see
below). Despite the name, it's already the *complete* historical file, not a trimmed
sample -- "sample_alerts.csv" just reflects that it's the small-enough-to-commit one.

Raw columns: `region, started_at, finished_at, naive` (`naive=True` means the source
could not confirm an end time and estimated one as `started_at + 30 min`).

## Official dataset (downloaded on demand, not committed)

A second, government-channel-sourced dataset from the same repository, used in this
project as a cross-check against the volunteer data. At ~27 MB it's large enough that
committing it didn't seem worth it -- fetch it with:

```bash
python -c "from data_loader import download_reference_dataset; \
           download_reference_dataset('official', 'data/alerts_official_full.csv')"
```

No API token is required (it's a public GitHub file, not a live API call).

**Methodology note:** this source reports at oblast level until ~December 2025, then
mostly at raion (district) level -- a real change made by the data publisher, not
something we introduced. `preprocessing.py` accounts for this explicitly (see its
`merge_overlapping_alerts` docstring); without that handling, naively counting rows
would make late-2025-onward alert counts look artificially inflated. (On the volunteer
dataset the merge is effectively a no-op — it has no within-oblast overlaps — which is
exactly why the official cross-check is where the merge earns its keep.)

## Live API (optional, not used by default)

`data_loader.fetch_from_alerts_in_ua()` can pull current/recent data directly from
the [alerts.in.ua API](https://devs.alerts.in.ua/). Requires a free, non-commercial
API token (request one at https://alerts.in.ua/api-request) set as the
`ALERTS_IN_UA_TOKEN` environment variable -- see `.env.example`. The pipeline never
requires this; it exists for pointing the project at fresh data later.

## Known limitations

- Both sources track **air-raid sirens specifically**, not strikes, casualties, or
  damage. An alert is a precaution, not a confirmed attack.
- Occupied or front-adjacent territory (Crimea, parts of Luhansk/Donetsk) is
  under-represented: alerts.in.ua's own documentation notes that two "permanent" siren
  states (Luhansk since April 2022, Crimea since December 2024) aren't tracked as
  discrete alert records by either source. Absence of alerts there reflects broken
  alert infrastructure, not the absence of danger.
- The forecast captures the *level* and uncertainty of daily activity, not individual
  spikes: attack intensity is driven by exogenous events no univariate time-series
  model can see.

---

## AI as the primary engineering tool

Per the assignment, AI was the primary engineering tool for this project: the
architecture, the canonical-schema design, the cleaning logic, the modelling choices,
and this README were developed in dialogue with an AI assistant, with each decision
reviewed, run, and corrected against the real data. See the submitted AI log for the
full conversation, including the things that went wrong and how they were fixed.

## Attribution & license

Data © the `ukrainian-air-raid-sirens-dataset` maintainers (MIT), sourced from eTryvoga
and public government channels. This analysis code is provided under the MIT license.

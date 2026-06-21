"""
main.py

End-to-end pipeline for the Ukrainian air-raid alert time-series analysis. Runs from a
local CSV by default (fully reproducible, no token needed) and prints a key-findings
summary plus saves every figure to outputs/figures/.

    python main.py                                  # defaults: data/sample_alerts.csv
    python main.py --data path/to.csv --test-days 30 --horizon 14
    python main.py --target alert_minutes           # forecast alert-minutes instead of counts

The optional --fetch flag pulls recent data live from the alerts.in.ua API instead
(requires ALERTS_IN_UA_TOKEN; see README / .env.example).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from data_loader import load_local_csv, fetch_from_alerts_in_ua, fetch_active_alerts
from preprocessing import clean_and_build_episodes
import eda as eda_mod
import forecasting as fc
import visualization as viz

# Load ALERTS_IN_UA_TOKEN from a local .env (gitignored) next to this file, so the
# optional API paths work without exporting it by hand. No-op when there is no .env.
load_dotenv(Path(__file__).resolve().parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Air-raid alert time-series analysis")
    p.add_argument("--data", default="data/sample_alerts.csv", help="local CSV path")
    p.add_argument("--source", default="auto", choices=["auto", "volunteer", "official"])
    p.add_argument("--outdir", default="outputs/figures", help="where to save figures")
    p.add_argument("--target", default="count", choices=["count", "alert_minutes"])
    p.add_argument("--test-days", type=int, default=30, help="length of held-out test window")
    p.add_argument("--horizon", type=int, default=14, help="future forecast horizon (days)")
    p.add_argument("--seasonal-period", type=int, default=7, help="seasonal period (7=weekly)")
    p.add_argument("--max-duration-hours", type=float, default=24.0,
                   help="cap for pathological single-record durations")
    p.add_argument("--fetch", action="store_true",
                   help="fetch per-oblast HISTORY live from alerts.in.ua instead of reading --data")
    p.add_argument("--fetch-active", action="store_true",
                   help="fetch CURRENT active alerts (a snapshot) from alerts.in.ua, save to "
                        "data/active_snapshot.csv, and exit (a snapshot is not a time series)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    # Optional: real-time snapshot of currently-active alerts, then exit. A single
    # snapshot is not a time series, so this deliberately does NOT run the forecasting
    # pipeline -- it's a live-monitoring convenience / a way to start your own log.
    if args.fetch_active:
        active = fetch_active_alerts()
        Path("data").mkdir(exist_ok=True)
        out_csv = "data/active_snapshot.csv"
        active.to_csv(out_csv, index=False)
        if len(active):
            locations = sorted(active["oblast"].dropna().unique())
            logger.info("%d active alert(s) right now across %d location(s): %s",
                        len(active), len(locations), ", ".join(locations[:20]))
        else:
            logger.info("No active alerts right now.")
        logger.info("Saved snapshot -> %s (use the CSV/history path for the analysis).", out_csv)
        return

    # 1. Load -------------------------------------------------------------------
    if args.fetch:
        logger.info("Fetching live data from alerts.in.ua (this respects rate limits)...")
        raw = fetch_from_alerts_in_ua()
    else:
        logger.info("Loading local CSV: %s", args.data)
        raw = load_local_csv(args.data, source=args.source)
    logger.info("Loaded %s raw alert records.", f"{len(raw):,}")

    # 2. Clean & build episodes -------------------------------------------------
    episodes = clean_and_build_episodes(raw, max_duration_hours=args.max_duration_hours)
    logger.info("Built %s alert episodes (unit of analysis).", f"{len(episodes):,}")

    # 3. EDA --------------------------------------------------------------------
    results = eda_mod.run_eda(episodes)
    eda_mod.print_eda_summary(results)
    viz.plot_daily_series(results["per_day"], args.outdir)
    viz.plot_hour_dow_heatmap(results["hour_dow"], args.outdir)
    viz.plot_region_ranking(results["region_ranking"], args.outdir)
    viz.plot_duration_distribution(results["durations"], args.outdir)

    # 4. Build the modelling series + stationarity / decomposition --------------
    series = fc.build_daily_series(episodes, value=args.target)
    logger.info("Daily series '%s': %d days (%s -> %s).",
                series.name, len(series), series.index.min().date(), series.index.max().date())
    fc.adf_test(series)
    viz.plot_stl(fc.stl_decompose(series, period=args.seasonal_period), args.outdir)
    viz.plot_acf_pacf(series, args.outdir)

    # 5. Backtest: baselines vs SARIMA ------------------------------------------
    bt = fc.evaluate_all_models(series, test_days=args.test_days,
                                seasonal_period=args.seasonal_period)
    viz.plot_backtest(bt["train"], bt["test"], bt["forecasts"], bt["sarima_ci"], args.outdir)

    # 6. Future forecast with prediction interval -------------------------------
    mean, lo, hi = fc.forecast_future(series, steps=args.horizon,
                                      order=bt["sarima_order"],
                                      seasonal_order=bt["sarima_seasonal_order"])
    viz.plot_future_forecast(series, mean, lo, hi, args.outdir)

    # 7. Key findings -----------------------------------------------------------
    m = bt["metrics"]
    logger.info("=" * 70)
    logger.info("KEY FINDINGS")
    logger.info("  Forecast target: %s", series.name)
    logger.info("  Backtest (last %d days) RMSE -> naive %.2f | seasonal-naive %.2f | SARIMA %.2f",
                args.test_days, m.loc["naive", "RMSE"], m.loc["seasonal_naive", "RMSE"],
                m.loc["sarima", "RMSE"])
    logger.info("  Best model: %s. SARIMA beats seasonal-naive baseline: %s.",
                bt["best_model"], bt["sarima_beats_seasonal_naive"])
    logger.info("  Next %d days mean forecast: %.1f episodes/day (range %.1f-%.1f).",
                args.horizon, mean.mean(), mean.min(), mean.max())
    logger.info("  Figures written to: %s", args.outdir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()

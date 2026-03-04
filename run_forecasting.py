#!/usr/bin/env python3
"""
Standalone Forecasting Script

Loads a CSV of feature-engineered data, trains the time series model,
generates forecasts, and optionally runs daily disaggregation.

Usage
-----
# Basic forecast from a prepared CSV:
python run_forecasting.py --input results/processed_data_engineered.csv

# Override model type and forecast horizon:
python run_forecasting.py --input data/engineered.csv --model xgboost --periods 12

# With daily disaggregation:
python run_forecasting.py --input data/engineered.csv --daily

# Specify a segment group-by column:
python run_forecasting.py --input data/engineered.csv --group-by "Profit Center"

# Dry run (no model training):
python run_forecasting.py --input data/engineered.csv --dry-run
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np

from rct_forecast.config.config_manager import ConfigManager
from rct_forecast.forecasting.time_series_forecaster import TimeSeriesForecaster
from rct_forecast.forecasting.daily_allocator import (
    DailyAllocator, DailyAllocationConfig,
    build_daily_totals, daily_to_monthly, daily_to_weekly,
)
from rct_forecast.utils.logging_utils import setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the RCT forecasting pipeline on an engineered data CSV."
    )
    parser.add_argument(
        "--config", type=str, default="config/default.yml",
        help="Path to YAML config file (default: config/default.yml)",
    )
    parser.add_argument(
        "--input", type=str, required=True,
        help="Path to input CSV (feature-engineered data)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Output directory for forecast CSVs (default: results/)",
    )
    parser.add_argument(
        "--model", type=str,
        choices=["xgboost", "lightgbm", "random_forest", "linear", "prophet"],
        default=None,
        help="Override model type from config",
    )
    parser.add_argument(
        "--periods", type=int, default=None,
        help="Number of months to forecast (overrides config)",
    )
    parser.add_argument(
        "--group-by", type=str, default=None, dest="group_by",
        help="Segment column for per-segment forecasting (e.g. 'Profit Center')",
    )
    parser.add_argument(
        "--target-column", type=str, default=None, dest="target_column",
        help="Target revenue column name (default: from config)",
    )
    parser.add_argument(
        "--date-column", type=str, default=None, dest="date_column",
        help="Date column name (default: from config)",
    )
    parser.add_argument(
        "--daily", action="store_true",
        help="Run daily disaggregation after monthly forecast",
    )
    parser.add_argument(
        "--dry-run", action="store_true", dest="dry_run",
        help="Load data and validate but skip model training",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # ── Configuration ─────────────────────────────────────────────────────
    config = ConfigManager(config_path=args.config)
    logger = setup_logging(config)
    logger.info("Forecasting Script")
    logger.info("  Config : %s", args.config)
    logger.info("  Input  : %s", args.input)

    # Apply CLI overrides
    if args.model:
        config.update({"forecasting": {"model_type": args.model}})
    if args.dry_run:
        config.update({"forecasting": {"dry_run": True}})

    # ── Resolve column names ───────────────────────────────────────────────
    target_column = args.target_column or config.get("data_source.amount_column", "Actual")
    date_column   = args.date_column   or config.get("data_source.date_column",   "Year Period")
    periods       = args.periods       or config.get("forecasting.forecast_horizon", 12)

    # ── Load data ──────────────────────────────────────────────────────────
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1

    df = pd.read_csv(input_path)
    logger.info("Loaded %d rows x %d columns", *df.shape)

    # ── Resolve group-by ───────────────────────────────────────────────────
    group_by = args.group_by
    if group_by is None:
        key_cols = config.get("data_source.key_columns", [])
        segment_level = str(config.get("forecasting.segment_level", "company")).lower()
        if segment_level in {"rollup_shop", "pc", "profit_center"}:
            for candidate in ["Roll Up Shop", "roll_up_shop", "Profit Center", "profit_center"]:
                if candidate in df.columns:
                    group_by = candidate
                    break
        elif key_cols:
            group_by = key_cols[0] if key_cols[0] in df.columns else None

    if group_by:
        logger.info("Segment column: %s  (%d segments)", group_by, df[group_by].nunique())
    else:
        logger.info("Segment column: None (single-series mode)")

    # ── Output directory ───────────────────────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.dry_run:
        logger.info("DRY RUN: skipping model training")
        logger.info("  Columns available : %s", list(df.columns))
        logger.info("  Target column     : %s  (present=%s)", target_column, target_column in df.columns)
        logger.info("  Date column       : %s  (present=%s)", date_column,   date_column   in df.columns)
        return 0

    # ── Train & forecast ───────────────────────────────────────────────────
    forecaster = TimeSeriesForecaster(config)

    forecaster.fit(
        df, target_column, date_column,
        group_by=group_by,
        already_prepared=True,
    )
    logger.info("Model training complete  (type=%s)", config.get("forecasting.model_type"))

    predictions = forecaster.predict(periods=periods)
    logger.info("Generated %d prediction rows", len(predictions))

    # Evaluate on held-out test set if available
    if forecaster.test_data is not None and len(forecaster.test_data) > 0:
        metrics = forecaster.evaluate(forecaster.test_data, target_column, date_column)
        logger.info("Test metrics: %s", metrics)

    # Save monthly predictions
    pred_file = output_dir / f"predictions_{ts}.csv"
    predictions.to_csv(pred_file, index=False)
    logger.info("Predictions saved: %s", pred_file)

    # ── Daily disaggregation (optional) ───────────────────────────────────
    if args.daily:
        logger.info("Running daily disaggregation")
        try:
            daily_cfg = DailyAllocationConfig.from_config(config)
            date_col_src = config.get("data_source.date_column", "Year Period")
            daily_df = build_daily_totals(df, date_column=date_col_src, amount_column=target_column)

            pred_date_col = next(
                (c for c in ["date", date_column, "ds"] if c in predictions.columns), None
            )
            pred_val_col = next(
                (c for c in ["y_pred", "prediction", "yhat"] if c in predictions.columns), None
            )
            if pred_date_col is None or pred_val_col is None:
                logger.error("Cannot find date/value columns in predictions: %s", list(predictions.columns))
                return 1

            month_fc = predictions[[pred_date_col, pred_val_col]].copy()
            month_fc.columns = ["month_start", "forecast_total"]
            month_fc["month_start"] = pd.to_datetime(month_fc["month_start"])
            month_fc = month_fc.groupby("month_start", as_index=False)["forecast_total"].sum()

            allocator = DailyAllocator(config)
            allocator.set_daily_history(daily_df)
            allocator.set_monthly_forecasts(month_fc)

            daily_preds = allocator.predict_daily(
                as_of_date=daily_cfg.as_of_date,
                horizon_months=periods,
            )

            daily_file = output_dir / f"daily_predictions_{ts}.csv"
            daily_preds.to_csv(daily_file, index=False)
            logger.info("Daily predictions saved: %s  (%d rows)", daily_file, len(daily_preds))

            # Weekly rollup
            weekly_preds = daily_to_weekly(daily_preds, date_column="date", value_column="y_pred")
            weekly_file = output_dir / f"weekly_predictions_{ts}.csv"
            weekly_preds.to_csv(weekly_file, index=False)
            logger.info("Weekly predictions saved: %s  (%d rows)", weekly_file, len(weekly_preds))

        except Exception as exc:
            logger.error("Daily disaggregation failed: %s", exc, exc_info=True)
            return 1

    logger.info("Forecasting complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

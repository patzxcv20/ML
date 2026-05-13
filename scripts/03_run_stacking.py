"""End-to-end: load features → run stacking → save OOF/OOS predictions."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_PROC, IS_FRACTION, OUTPUTS
from src.stacking import run_stacking


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true",
                        help="Quick sanity run: 2 walk-forward folds, fewer DL epochs.")
    args = parser.parse_args()

    if args.quick:
        import config as _cfg
        _cfg.DL_MAX_EPOCHS = 3

    features = pd.read_parquet(DATA_PROC / "features.parquet")
    target = pd.read_parquet(DATA_PROC / "target.parquet")["target"]

    # Drop bars where the rolling feature window has insufficient history (any NaN
    # in 'ret_42' i.e. the longest-lookback feature).
    features = features.dropna(subset=["ret_42"])
    # Keep only rows whose timestamps are common to all coins (panel integrity).
    full_coin_count = features.index.get_level_values("coin").nunique()
    counts = features.groupby(level="timestamp").size()
    good_ts = counts[counts == full_coin_count].index
    features = features.loc[features.index.get_level_values("timestamp").isin(good_ts)]
    target = target.reindex(features.index)

    result = run_stacking(features, target, IS_FRACTION, quick=args.quick)

    result.oof.to_parquet(OUTPUTS / "oof_predictions.parquet")
    result.oos_base.to_parquet(OUTPUTS / "oos_base_predictions.parquet")
    result.oos_ensemble.to_frame("ensemble").to_parquet(OUTPUTS / "oos_ensemble_predictions.parquet")
    print("written: oof_predictions, oos_base_predictions, oos_ensemble_predictions")


if __name__ == "__main__":
    main()

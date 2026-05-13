"""Load saved base learners + meta-learner and produce OOS predictions.

Demonstrates the inference path: no training, just load + predict. Useful for
re-scoring new data without retraining the whole stack.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_PROC, IS_FRACTION, MODELS_DIR, OUTPUTS
from src.base_learners import (
    ArimaLearner,
    GRULearner,
    LSTMLearner,
    RFLearner,
    TransformerLearner,
)
from src.meta_learner import XGBMeta
from src.splits import in_out_split


def main() -> None:
    features = pd.read_parquet(DATA_PROC / "features.parquet")
    features = features.dropna(subset=["ret_42"])
    full_coin_count = features.index.get_level_values("coin").nunique()
    counts = features.groupby(level="timestamp").size()
    good_ts = counts[counts == full_coin_count].index
    features = features.loc[features.index.get_level_values("timestamp").isin(good_ts)]

    all_ts = pd.DatetimeIndex(sorted(set(features.index.get_level_values("timestamp"))))
    _is_ts, oos_ts = in_out_split(all_ts, IS_FRACTION)

    learner_classes = [ArimaLearner, RFLearner, LSTMLearner, GRULearner, TransformerLearner]
    learners = [cls.load(MODELS_DIR / cls.name) for cls in learner_classes]

    oos_base = pd.DataFrame(
        index=features.loc[features.index.get_level_values("timestamp").isin(oos_ts)].index,
        columns=[l.name for l in learners],
        dtype="float64",
    )
    for learner in learners:
        pred = learner.predict(features, oos_ts).reindex(oos_base.index).dropna()
        oos_base.loc[pred.index, learner.name] = pred.values
        print(f"  {learner.name}: {pred.notna().sum()} preds")

    meta = XGBMeta.load(MODELS_DIR / "meta")
    oos_ens = meta.predict(oos_base)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    oos_base.to_parquet(OUTPUTS / "oos_base_predictions_reloaded.parquet")
    oos_ens.to_frame("ensemble").to_parquet(OUTPUTS / "oos_ensemble_predictions_reloaded.parquet")
    print(f"\nWrote reloaded predictions for {len(oos_ts)} OOS timestamps.")


if __name__ == "__main__":
    main()

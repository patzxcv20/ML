"""
Orchestrate the stacking pipeline:
  1. Walk-forward CV inside the in-sample window → OOF predictions per base learner.
  2. Refit each base learner on the full IS window → OOS predictions per base learner.
  3. Train XGB meta-learner on OOF; apply to OOS base-learner preds → ensemble OOS preds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd
from tqdm import tqdm

from config import MODELS_DIR
from src.base_learners import (
    ArimaLearner,
    BaseLearner,
    GRULearner,
    LSTMLearner,
    RFLearner,
    TransformerLearner,
)
from src.meta_learner import XGBMeta
from src.splits import in_out_split, walk_forward


def default_learners() -> list[BaseLearner]:
    return [
        ArimaLearner(),
        RFLearner(),
        LSTMLearner(),
        GRULearner(),
        TransformerLearner(),
    ]


@dataclass
class StackingResult:
    oof: pd.DataFrame                                 # IS OOF predictions per base learner
    oos_base: pd.DataFrame                            # OOS predictions per base learner
    oos_ensemble: pd.Series                           # OOS predictions from XGB meta
    is_ts: pd.DatetimeIndex = field(repr=False)
    oos_ts: pd.DatetimeIndex = field(repr=False)


def run_stacking(
    features: pd.DataFrame,
    target: pd.Series,
    is_fraction: float,
    learners: Iterable[BaseLearner] | None = None,
    quick: bool = False,
    save_models: bool = True,
    models_dir: Path | None = None,
) -> StackingResult:
    all_ts = pd.DatetimeIndex(sorted(set(features.index.get_level_values("timestamp"))))
    is_ts, oos_ts = in_out_split(all_ts, is_fraction)

    learners = list(learners) if learners is not None else default_learners()
    by_name = {l.name: l for l in learners}

    # --- 1) OOF predictions via walk-forward CV inside IS ---
    oof = pd.DataFrame(index=features.loc[features.index.get_level_values("timestamp").isin(is_ts)].index,
                       columns=[l.name for l in learners], dtype="float64")
    folds = list(walk_forward(is_ts))
    if quick:
        folds = folds[:2]
    print(f"Walk-forward folds: {len(folds)} (in-sample bars: {len(is_ts)}, oos bars: {len(oos_ts)})")

    for fold in tqdm(folds, desc="walk-forward"):
        for learner in learners:
            learner.fit(features, target, fold.train_ts)
            pred = learner.predict(features, fold.test_ts)
            pred = pred.reindex(oof.index).dropna()
            oof.loc[pred.index, learner.name] = pred.values
            # Warm-start next fold from this fold's weights (DL learners only;
            # others are no-ops).
            learner.set_warm_start(learner.warm_start_payload())

    # --- 2) Refit each base learner on full IS, predict on OOS ---
    out_models = Path(models_dir) if models_dir is not None else MODELS_DIR
    oos_base = pd.DataFrame(index=features.loc[features.index.get_level_values("timestamp").isin(oos_ts)].index,
                            columns=[l.name for l in learners], dtype="float64")
    for learner in tqdm(learners, desc="refit IS → predict OOS"):
        learner.fit(features, target, is_ts)
        pred = learner.predict(features, oos_ts)
        pred = pred.reindex(oos_base.index).dropna()
        oos_base.loc[pred.index, learner.name] = pred.values
        if save_models:
            try:
                learner.save(out_models / learner.name)
            except Exception as e:
                print(f"[warn] could not save {learner.name}: {e}")

    # --- 3) Meta-learner on OOF, applied to OOS base predictions ---
    meta = XGBMeta()
    meta.fit(oof, target)
    oos_ensemble = meta.predict(oos_base)
    if save_models:
        try:
            meta.save(out_models / "meta")
        except Exception as e:
            print(f"[warn] could not save meta: {e}")

    return StackingResult(
        oof=oof, oos_base=oos_base, oos_ensemble=oos_ensemble, is_ts=is_ts, oos_ts=oos_ts
    )

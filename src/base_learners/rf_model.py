"""Random Forest base learner (panel regression on the cross-sectional rank target)."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import RF_MAX_DEPTH, RF_MIN_LEAF, RF_N_ESTIMATORS, SEED

from .base import BaseLearner


class RFLearner(BaseLearner):
    name = "rf"

    def __init__(self) -> None:
        self.model: RandomForestRegressor | None = None
        self._feature_cols: list[str] | None = None

    def fit(self, features: pd.DataFrame, target: pd.Series, train_ts: pd.DatetimeIndex) -> None:
        X_full = features.loc[features.index.get_level_values("timestamp").isin(train_ts)]
        y_full = target.reindex(X_full.index)
        # Keep rows where target is finite; impute missing feature values with 0
        # (xrank features are centered at 0, OI changes default to 0 = no change).
        mask = y_full.notna()
        X = X_full[mask]
        y = y_full[mask].astype(float)
        self._feature_cols = [c for c in X.columns if c not in ("timestamp", "coin")]
        Xv = X[self._feature_cols].fillna(0.0).values
        self.model = RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            min_samples_leaf=RF_MIN_LEAF,
            n_jobs=-1,
            random_state=SEED,
        )
        self.model.fit(Xv, y.values)

    def predict(self, features: pd.DataFrame, test_ts: pd.DatetimeIndex) -> pd.Series:
        assert self.model is not None and self._feature_cols is not None
        X_full = features.loc[features.index.get_level_values("timestamp").isin(test_ts)]
        cols = self._feature_cols
        Xv = X_full[cols].copy()
        # impute NaNs in features with 0 (post-rank features are centered around 0)
        Xv = Xv.fillna(0.0).values
        preds = self.model.predict(Xv)
        s = pd.Series(preds, index=X_full.index, name=self.name).sort_index()
        return s

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "feature_cols": self._feature_cols}, directory / "rf.joblib")

    @classmethod
    def load(cls, directory: Path) -> "RFLearner":
        obj = cls()
        state = joblib.load(directory / "rf.joblib")
        obj.model = state["model"]
        obj._feature_cols = state["feature_cols"]
        return obj

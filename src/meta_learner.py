"""XGBoost meta-learner trained on the OOF predictions matrix from base learners."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from config import (
    SEED,
    XGB_COLSAMPLE,
    XGB_LAMBDA,
    XGB_LR,
    XGB_MAX_DEPTH,
    XGB_N_ESTIMATORS,
    XGB_SUBSAMPLE,
)


class XGBMeta:
    name = "ensemble"

    def __init__(self) -> None:
        self.model: xgb.XGBRegressor | None = None
        self._cols: list[str] | None = None

    def fit(self, oof: pd.DataFrame, target: pd.Series) -> None:
        """oof: DataFrame indexed by (timestamp, coin), columns = base-learner names.
        target: Series with matching index (cross-sectional rank target)."""
        df = oof.copy()
        df = df.dropna(axis=0, how="any")
        y = target.reindex(df.index).astype(float)
        mask = y.notna()
        df = df[mask]
        y = y[mask]
        self._cols = list(df.columns)

        # Tail 10% as validation for early stopping
        ts_sorted = sorted(set(df.index.get_level_values("timestamp")))
        cut = max(1, int(len(ts_sorted) * 0.9))
        train_ts = set(ts_sorted[:cut])
        val_ts = set(ts_sorted[cut:])
        tr_mask = df.index.get_level_values("timestamp").isin(train_ts)
        val_mask = df.index.get_level_values("timestamp").isin(val_ts)

        self.model = xgb.XGBRegressor(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LR,
            subsample=XGB_SUBSAMPLE,
            colsample_bytree=XGB_COLSAMPLE,
            reg_lambda=XGB_LAMBDA,
            random_state=SEED,
            n_jobs=-1,
            tree_method="hist",
            early_stopping_rounds=20 if val_mask.any() else None,
            eval_metric="rmse",
        )
        eval_set = [(df.loc[val_mask, self._cols].values, y[val_mask].values)] if val_mask.any() else None
        self.model.fit(
            df.loc[tr_mask, self._cols].values,
            y[tr_mask].values,
            eval_set=eval_set,
            verbose=False,
        )

    def predict(self, base_preds: pd.DataFrame) -> pd.Series:
        assert self.model is not None and self._cols is not None
        X = base_preds[self._cols].copy()
        # Impute missing per-row via row mean of base preds (handles a learner skipping a row)
        X = X.apply(lambda col: col.fillna(X.mean(axis=1)), axis=0)
        X = X.fillna(0.0)
        preds = self.model.predict(X.values)
        return pd.Series(preds, index=base_preds.index, name=self.name).sort_index()

    def save(self, directory: Path) -> None:
        assert self.model is not None and self._cols is not None
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(directory / "meta.xgb"))
        with open(directory / "meta_cols.json", "w") as f:
            json.dump(self._cols, f)

    @classmethod
    def load(cls, directory: Path) -> "XGBMeta":
        obj = cls()
        obj.model = xgb.XGBRegressor()
        obj.model.load_model(str(directory / "meta.xgb"))
        with open(directory / "meta_cols.json", "r") as f:
            obj._cols = json.load(f)
        return obj

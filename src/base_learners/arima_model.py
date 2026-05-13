"""ARIMA base learner backed by statsmodels SARIMAX.

For each coin, fits a fixed-order SARIMAX(1,0,1) on the training-window 1-bar
log returns. Per-coin fits are cached in `self._coin_models` so they can be
saved and reloaded for inference. At predict() time we extend each cached model
with new observations via `results.append(..., refit=False)` (cheap),
forecast 6 steps ahead, and sum to get the 24H cumulative return.

The per-coin scalar forecasts are cross-sectionally ranked across coins at each
timestamp to match the rank-target scale used elsewhere.
"""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

from config import COINS, FORWARD_BARS

from .base import BaseLearner


_ARIMA_ORDER = (1, 0, 1)


def _fit_arima(train_vals: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train_vals,
            order=_ARIMA_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        return model.fit(disp=False, method="lbfgs", maxiter=50)


class ArimaLearner(BaseLearner):
    name = "arima"

    def __init__(self) -> None:
        self._train_ts: pd.DatetimeIndex | None = None
        self._coin_models: dict[str, object] = {}

    def fit(self, features: pd.DataFrame, target: pd.Series, train_ts: pd.DatetimeIndex) -> None:
        self._train_ts = pd.DatetimeIndex(sorted(set(train_ts)))
        self._coin_models = {}
        for coin in COINS:
            try:
                series = features.xs(coin, level="coin")["ret_1"].reindex(self._train_ts).astype(float)
            except KeyError:
                continue
            train_vals = series.dropna().values
            if len(train_vals) < 50:
                continue
            try:
                self._coin_models[coin] = _fit_arima(train_vals)
            except Exception:
                continue

    def predict(self, features: pd.DataFrame, test_ts: pd.DatetimeIndex) -> pd.Series:
        assert self._train_ts is not None, "fit() first"
        preds: dict[tuple[pd.Timestamp, str], float] = {}

        for coin in COINS:
            model = self._coin_models.get(coin)
            if model is None:
                for t in test_ts:
                    preds[(t, coin)] = 0.0
                continue

            try:
                series = features.xs(coin, level="coin")["ret_1"].reindex(test_ts).astype(float)
            except KeyError:
                for t in test_ts:
                    preds[(t, coin)] = 0.0
                continue

            test_vals = series.values
            cur = model
            for i, t in enumerate(test_ts):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fc = cur.forecast(steps=FORWARD_BARS)
                    preds[(t, coin)] = float(np.nansum(np.asarray(fc)))
                except Exception:
                    preds[(t, coin)] = 0.0

                obs = test_vals[i]
                if np.isfinite(obs):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            cur = cur.append([float(obs)], refit=False)
                    except Exception:
                        pass

        if not preds:
            return pd.Series(dtype="float64", name=self.name)

        s = pd.Series(preds, dtype="float64")
        s.index = pd.MultiIndex.from_tuples(s.index, names=["timestamp", "coin"])
        s = s.sort_index()

        ranks = s.groupby(level="timestamp").rank(pct=False)
        n = ranks.groupby(level="timestamp").transform("count")
        mean_rank = (n + 1) / 2.0
        out = (ranks - mean_rank) / (n / 2.0)
        out.name = self.name
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / "arima.pkl", "wb") as f:
            pickle.dump({"coin_models": self._coin_models}, f)

    @classmethod
    def load(cls, directory: Path) -> "ArimaLearner":
        obj = cls()
        with open(directory / "arima.pkl", "rb") as f:
            state = pickle.load(f)
        obj._coin_models = state["coin_models"]
        obj._train_ts = pd.DatetimeIndex([])  # placeholder; predict only uses cached models
        return obj

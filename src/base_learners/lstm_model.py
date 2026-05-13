"""LSTM base learner."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn

from config import DL_DROPOUT, DL_HIDDEN, DL_LAYERS

from .base import BaseLearner
from .seq_dataset import (
    get_state,
    load_torch_learner,
    predict_sequence_model,
    save_torch_learner,
    train_sequence_model,
)


class _LSTMNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=DL_HIDDEN,
            num_layers=DL_LAYERS,
            dropout=DL_DROPOUT,
            batch_first=True,
        )
        self.head = nn.Sequential(nn.Dropout(DL_DROPOUT), nn.Linear(DL_HIDDEN, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class LSTMLearner(BaseLearner):
    name = "lstm"

    def __init__(self) -> None:
        self.model: _LSTMNet | None = None
        self.scaler = None
        self._feature_cols: list[str] | None = None
        self._warm: dict | None = None

    def warm_start_payload(self) -> dict | None:
        return None if self.model is None else get_state(self.model)

    def set_warm_start(self, payload: dict | None) -> None:
        self._warm = payload

    def fit(self, features: pd.DataFrame, target: pd.Series, train_ts: pd.DatetimeIndex) -> None:
        self._feature_cols = [c for c in features.columns if c not in ("timestamp", "coin")]
        net = _LSTMNet(n_features=len(self._feature_cols))
        self.model, self.scaler = train_sequence_model(
            net, features, target, train_ts, self._feature_cols, warm_state=self._warm
        )

    def predict(self, features: pd.DataFrame, test_ts: pd.DatetimeIndex) -> pd.Series:
        assert self.model is not None and self.scaler is not None and self._feature_cols is not None
        return predict_sequence_model(
            self.model, features, test_ts, self._feature_cols, self.scaler, self.name
        )

    def save(self, directory: Path) -> None:
        assert self.model is not None and self.scaler is not None and self._feature_cols is not None
        save_torch_learner(directory, self.name, self.model, self.scaler, self._feature_cols)

    @classmethod
    def load(cls, directory: Path) -> "LSTMLearner":
        obj = cls()
        obj.model, obj.scaler, obj._feature_cols = load_torch_learner(directory, cls.name, _LSTMNet)
        return obj

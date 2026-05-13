"""Transformer encoder base learner."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch import nn

from config import (
    DL_DROPOUT,
    DL_HIDDEN,
    DL_LAYERS,
    SEQ_LEN,
    TRANSFORMER_FFN,
    TRANSFORMER_NHEAD,
)

from .base import BaseLearner
from .seq_dataset import (
    get_state,
    load_torch_learner,
    predict_sequence_model,
    save_torch_learner,
    train_sequence_model,
)


class _TransformerNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.input_proj = nn.Linear(n_features, DL_HIDDEN)
        self.pos = nn.Parameter(torch.zeros(1, SEQ_LEN, DL_HIDDEN))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=DL_HIDDEN,
            nhead=TRANSFORMER_NHEAD,
            dim_feedforward=TRANSFORMER_FFN,
            dropout=DL_DROPOUT,
            batch_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=DL_LAYERS)
        self.head = nn.Sequential(nn.LayerNorm(DL_HIDDEN), nn.Dropout(DL_DROPOUT), nn.Linear(DL_HIDDEN, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos[:, : x.shape[1]]
        h = self.enc(h)
        return self.head(h.mean(dim=1))


class TransformerLearner(BaseLearner):
    name = "transformer"

    def __init__(self) -> None:
        self.model: _TransformerNet | None = None
        self.scaler = None
        self._feature_cols: list[str] | None = None
        self._warm: dict | None = None

    def warm_start_payload(self) -> dict | None:
        return None if self.model is None else get_state(self.model)

    def set_warm_start(self, payload: dict | None) -> None:
        self._warm = payload

    def fit(self, features: pd.DataFrame, target: pd.Series, train_ts: pd.DatetimeIndex) -> None:
        self._feature_cols = [c for c in features.columns if c not in ("timestamp", "coin")]
        net = _TransformerNet(n_features=len(self._feature_cols))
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
    def load(cls, directory: Path) -> "TransformerLearner":
        obj = cls()
        obj.model, obj.scaler, obj._feature_cols = load_torch_learner(directory, cls.name, _TransformerNet)
        return obj

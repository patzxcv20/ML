"""Common interface for stacking base learners."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class BaseLearner(ABC):
    name: str = "base"

    @abstractmethod
    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        train_ts: pd.DatetimeIndex,
    ) -> None:
        """Fit the learner on rows whose timestamp ∈ train_ts."""

    @abstractmethod
    def predict(
        self,
        features: pd.DataFrame,
        test_ts: pd.DatetimeIndex,
    ) -> pd.Series:
        """Predict on rows whose timestamp ∈ test_ts.
        Returns a Series indexed by (timestamp, coin) with the predicted
        cross-sectional rank (any monotone transform of rank is fine; the
        meta-learner standardizes its inputs effectively via XGB)."""

    def warm_start_payload(self) -> dict | None:
        """Optional: return state to pass to the next fold's `set_warm_start`."""
        return None

    def set_warm_start(self, payload: dict | None) -> None:
        """Optional: load state from previous fold."""
        return None

    def save(self, directory: Path) -> None:
        """Persist fitted state to `directory`. Default: no-op."""
        return None

    @classmethod
    def load(cls, directory: Path) -> "BaseLearner":
        """Load a fitted learner from `directory`. Default: fresh instance."""
        return cls()

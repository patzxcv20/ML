"""
Walk-forward CV iterator over an ordered list of unique timestamps.

Walks an expanding training window forward in time, producing non-overlapping
test windows. Used inside the in-sample period only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import pandas as pd

from config import WF_INITIAL_TRAIN_BARS, WF_STEP_BARS, WF_TEST_BARS


@dataclass
class Fold:
    fold_id: int
    train_ts: pd.DatetimeIndex
    test_ts: pd.DatetimeIndex


def walk_forward(
    timestamps: pd.DatetimeIndex,
    initial_train: int = WF_INITIAL_TRAIN_BARS,
    test_size: int = WF_TEST_BARS,
    step: int = WF_STEP_BARS,
) -> Iterator[Fold]:
    """Yield Folds covering `timestamps` with an expanding train window."""
    ts = pd.DatetimeIndex(sorted(set(timestamps)))
    n = len(ts)
    if n <= initial_train + test_size:
        raise ValueError(
            f"Not enough bars ({n}) for initial_train={initial_train} + test_size={test_size}."
        )
    train_end = initial_train
    fold_id = 0
    while train_end + test_size <= n:
        train_ts = ts[:train_end]
        test_ts = ts[train_end : train_end + test_size]
        yield Fold(fold_id=fold_id, train_ts=train_ts, test_ts=test_ts)
        fold_id += 1
        train_end += step


def in_out_split(timestamps: pd.DatetimeIndex, is_fraction: float) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    ts = pd.DatetimeIndex(sorted(set(timestamps)))
    cut = int(len(ts) * is_fraction)
    return ts[:cut], ts[cut:]

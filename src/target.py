"""
Forward 24H cross-sectional rank target.

For each coin at time t:
    fwd_ret(t) = log(close[t+H] / close[t])   where H = FORWARD_BARS
The target is the cross-sectional rank of fwd_ret across coins at the same t,
scaled to roughly [-1, +1] by (rank - mean_rank) / (n/2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import FORWARD_BARS


def build_target(panel: pd.DataFrame, horizon: int = FORWARD_BARS) -> pd.Series:
    """Returns Series indexed by (timestamp, coin) with the rank target in [-1, 1]."""
    wide_close = panel.pivot(index="timestamp", columns="coin", values="close").sort_index()
    log_close = np.log(wide_close)
    fwd_ret = (log_close.shift(-horizon) - log_close)  # (T, C); uses future closes

    # Cross-sectional rank per timestamp
    rank = fwd_ret.rank(axis=1, pct=False)  # 1..N (NaN preserved)
    n = rank.notna().sum(axis=1)
    mean_rank = (n + 1) / 2.0
    half_n = n.replace(0, np.nan) / 2.0
    target_wide = rank.sub(mean_rank, axis=0).div(half_n, axis=0)

    # Long-form, aligned to (timestamp, coin)
    long = target_wide.stack().rename("target")
    long.index.names = ["timestamp", "coin"]
    return long.sort_index()


def realized_fwd_returns(panel: pd.DataFrame, horizon: int = FORWARD_BARS) -> pd.Series:
    """Realized log forward returns (used for evaluation, NOT as model target)."""
    wide_close = panel.pivot(index="timestamp", columns="coin", values="close").sort_index()
    log_close = np.log(wide_close)
    fwd_ret = (log_close.shift(-horizon) - log_close)
    return fwd_ret.stack().rename("fwd_ret_24h").sort_index()


def realized_bar_returns(panel: pd.DataFrame) -> pd.Series:
    """Realized per-bar log returns for portfolio PnL calc."""
    wide_close = panel.pivot(index="timestamp", columns="coin", values="close").sort_index()
    bar_ret = np.log(wide_close).diff()
    return bar_ret.stack().rename("bar_ret").sort_index()

"""Evaluation metrics: IC, ICIR, Hit Rate, Sharpe, Max Drawdown."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import BARS_PER_YEAR, FORWARD_BARS

from .portfolio import long_short_weights, portfolio_returns


def _per_timestamp_ic(pred: pd.Series, realized: pd.Series) -> pd.Series:
    """Spearman rank correlation at each timestamp; returns one value per t."""
    df = pd.concat([pred.rename("p"), realized.rename("r")], axis=1).dropna()
    ics = []
    for t, sub in df.groupby(level="timestamp"):
        if len(sub) < 3:
            continue
        rho, _ = spearmanr(sub["p"].values, sub["r"].values)
        ics.append((t, rho))
    if not ics:
        return pd.Series(dtype="float64")
    return pd.Series([v for _, v in ics], index=[t for t, _ in ics]).sort_index()


def evaluate_predictions(
    pred: pd.Series,
    realized_fwd: pd.Series,
    realized_bar: pd.Series,
    cost_bps: float = 0.0,
) -> dict:
    """
    pred: predictions indexed by (timestamp, coin).
    realized_fwd: 24H log forward returns indexed by (timestamp, coin).
    realized_bar: 4H log returns indexed by (timestamp, coin).
    """
    pred = pred.dropna().sort_index()

    # IC at non-overlapping timestamps (every FORWARD_BARS-th bar) to reduce serial dep
    ts = pd.DatetimeIndex(sorted(set(pred.index.get_level_values("timestamp"))))
    keep_ts = ts[::FORWARD_BARS]
    p_keep = pred.loc[pred.index.get_level_values("timestamp").isin(keep_ts)]
    r_keep = realized_fwd.reindex(p_keep.index)
    ic_series = _per_timestamp_ic(p_keep, r_keep)
    mean_ic = float(ic_series.mean()) if len(ic_series) else float("nan")
    std_ic = float(ic_series.std(ddof=0)) if len(ic_series) > 1 else float("nan")
    n_ann = float(BARS_PER_YEAR / max(FORWARD_BARS, 1))
    icir = (mean_ic / std_ic * np.sqrt(n_ann)) if (std_ic and np.isfinite(std_ic) and std_ic > 0) else float("nan")

    # Hit rate: avg long-leg forward return > avg short-leg forward return (per decision bar).
    weights = long_short_weights(pred)
    fwd_wide = realized_fwd.unstack("coin").reindex(weights.index)
    long_avg = (weights.where(weights > 0).fillna(0.0) * fwd_wide).sum(axis=1)
    short_avg = (weights.where(weights < 0).fillna(0.0).abs() * fwd_wide).sum(axis=1)
    diff = (long_avg - short_avg).dropna()
    hit_rate = float((diff > 0).mean()) if len(diff) else float("nan")

    # Portfolio Sharpe + MDD (4H-stride compounded)
    pf = portfolio_returns(pred, realized_bar, cost_bps=cost_bps)
    if len(pf) == 0:
        return dict(IC=mean_ic, ICIR=icir, HitRate=hit_rate, Sharpe=float("nan"),
                    MaxDD=float("nan"), AnnReturn=float("nan"))
    ann_factor = np.sqrt(BARS_PER_YEAR)
    sharpe = float(pf.mean() / pf.std(ddof=0) * ann_factor) if pf.std(ddof=0) > 0 else float("nan")
    equity = pf.cumsum()  # log-equity curve
    max_dd = float((equity - equity.cummax()).min())  # in log space ≈ pct for small drawdowns
    ann_return = float(pf.mean() * BARS_PER_YEAR)

    return dict(
        IC=mean_ic,
        ICIR=icir,
        HitRate=hit_rate,
        Sharpe=sharpe,
        MaxDD=max_dd,
        AnnReturn=ann_return,
    )


def equity_curve(pred: pd.Series, realized_bar: pd.Series, cost_bps: float = 0.0) -> pd.Series:
    pf = portfolio_returns(pred, realized_bar, cost_bps=cost_bps)
    return pf.cumsum()

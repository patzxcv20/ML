"""Long-short top/bottom-N portfolio construction off predicted scores."""
from __future__ import annotations

import pandas as pd

from config import BOTTOM_N, FORWARD_BARS, TOP_N


def long_short_weights(scores: pd.Series, top_n: int = TOP_N, bottom_n: int = BOTTOM_N) -> pd.DataFrame:
    """At each timestamp, +1/top_n on top-N, -1/bottom_n on bottom-N; 0 otherwise."""
    df = scores.unstack("coin")  # (T, C)
    weights = pd.DataFrame(0.0, index=df.index, columns=df.columns)
    for t, row in df.iterrows():
        valid = row.dropna()
        if len(valid) < top_n + bottom_n:
            continue
        ranked = valid.sort_values(ascending=False)
        top = ranked.index[:top_n]
        bot = ranked.index[-bottom_n:]
        weights.loc[t, top] = 1.0 / top_n
        weights.loc[t, bot] = -1.0 / bottom_n
    return weights


def portfolio_returns(
    scores: pd.Series,
    realized_bar_returns: pd.Series,
    horizon: int = FORWARD_BARS,
    top_n: int = TOP_N,
    bottom_n: int = BOTTOM_N,
    cost_bps: float = 0.0,
) -> pd.Series:
    """
    Decision-at-t weights earn bar returns from t+1 .. t+horizon.
    To avoid double counting overlapping 24H forecasts (rebalancing every 4H),
    we divide each bar's exposure by `horizon` (each bar contributes 1/horizon of
    a stacked-position portfolio). Net result is a smoother daily curve.
    """
    weights = long_short_weights(scores, top_n=top_n, bottom_n=bottom_n)
    bar_ret = realized_bar_returns.unstack("coin").reindex(weights.index)

    # Stagger: weights at t earn ret at t+1..t+horizon. Build effective exposure per bar
    # by summing weights from prior `horizon` decision bars (each scaled 1/horizon).
    eff = sum(weights.shift(k) / horizon for k in range(1, horizon + 1))
    eff = eff.fillna(0.0)

    bar_pnl = (eff * bar_ret).sum(axis=1)

    # Transaction costs: charge on |weight change| × cost_bps. Note cost_bps applies
    # per side. With weight changes ~ 2/top_n per turn, 5 bps ≈ tiny.
    if cost_bps > 0.0:
        turnover = eff.diff().abs().sum(axis=1).fillna(0.0)
        bar_pnl = bar_pnl - turnover * (cost_bps / 10000.0)

    bar_pnl.name = "ret"
    return bar_pnl.dropna()

"""
Feature engineering for the panel.

Inputs: long-form panel from data_fetch.fetch_all() with columns
    [timestamp, coin, open, high, low, close, volume, funding, open_interest]

Output: wide feature DataFrame indexed by (timestamp, coin) with all feature columns.
All values at row (t, coin) use only information up to and including t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import OI_LOOKBACKS, RETURN_LOOKBACKS


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    roll_dn = down.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = roll_up / roll_dn.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _per_coin_features(g: pd.DataFrame, coin: str) -> pd.DataFrame:
    """Per-coin time series features. Input is one coin's chronologically sorted rows."""
    g = g.sort_values("timestamp").copy()
    close = g["close"]
    log_close = np.log(close)

    out = pd.DataFrame(index=g.index)
    # Assign the Series (not .values) so tz-aware dtype is preserved.
    out["timestamp"] = g["timestamp"]
    out["coin"] = coin

    # Multi-timeframe log returns
    for k in RETURN_LOOKBACKS:
        out[f"ret_{k}"] = log_close.diff(k).values

    # RSI and ATR/close
    out["rsi_14"] = _rsi(close, 14).values
    out["atr_14"] = (_atr(g["high"], g["low"], close, 14) / close).values

    # Volume ratio
    out["vol_ratio_20"] = (g["volume"] / g["volume"].rolling(20, min_periods=20).mean()).values

    # Funding rate raw + 24-bar rolling mean
    f = g["funding"]
    out["funding"] = f.values
    out["funding_mean_24"] = f.rolling(24, min_periods=24).mean().values

    # Open interest % changes
    oi = g["open_interest"]
    for k in OI_LOOKBACKS:
        out[f"oi_chg_{k}"] = oi.pct_change(k).replace([np.inf, -np.inf], np.nan).values

    return out


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Build the full feature panel with cross-sectional and BTC-relative columns."""
    # 1) Per-coin features (loop avoids the pandas 2.x groupby-apply column-exclusion behavior)
    parts = [_per_coin_features(g, coin) for coin, g in panel.groupby("coin", sort=False)]
    per_coin = pd.concat(parts, axis=0).reset_index(drop=True)

    # 2) Wide pivot for return columns to compute BTC-relative diffs
    ret_cols = [f"ret_{k}" for k in RETURN_LOOKBACKS]
    wide_rets = per_coin.pivot(index="timestamp", columns="coin", values=ret_cols)
    # BTC return per timeframe
    btc_rets = {k: wide_rets[(f"ret_{k}", "BTC")] for k in RETURN_LOOKBACKS}

    per_coin = per_coin.set_index(["timestamp", "coin"]).sort_index()
    for k in RETURN_LOOKBACKS:
        # broadcast BTC return to all coins at same timestamp
        coin_ret = per_coin[f"ret_{k}"]
        btc_aligned = btc_rets[k].reindex(coin_ret.index.get_level_values("timestamp")).to_numpy()
        per_coin[f"ret_{k}_vs_btc"] = coin_ret.to_numpy() - btc_aligned

    # 3) Cross-sectional ranks across coins at each timestamp
    rank_cols = (
        [f"ret_{k}" for k in RETURN_LOOKBACKS]
        + [f"ret_{k}_vs_btc" for k in RETURN_LOOKBACKS]
        + ["rsi_14", "atr_14", "vol_ratio_20", "funding", "funding_mean_24"]
        + [f"oi_chg_{k}" for k in OI_LOOKBACKS]
    )
    grouped = per_coin.groupby(level="timestamp")
    for col in rank_cols:
        per_coin[f"{col}_xrank"] = grouped[col].rank(pct=True) - 0.5  # centered in [-0.5, 0.5]

    return per_coin


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of model-input feature column names from a built feature panel."""
    skip = {"timestamp", "coin"}
    return [c for c in df.columns if c not in skip]


if __name__ == "__main__":
    from src.data_fetch import fetch_all
    panel = fetch_all()
    feats = build_features(panel)
    print(feats.shape)
    print(feats.columns.tolist())
    print("first non-NaN row per coin:")
    print(feats.dropna().groupby(level="coin").head(1).index.get_level_values("timestamp"))

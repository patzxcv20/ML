"""
Fetch OHLCV + funding rate + open interest from Binance USDⓈ-M perpetuals via ccxt.

Caches one parquet per coin in DATA_RAW. Aligns all coins to a common 4H UTC index.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import ccxt
import numpy as np
import pandas as pd

from config import (
    COINS,
    DATA_RAW,
    HISTORY_START,
    SYMBOLS,
    TIMEFRAME,
)

_MS_PER_BAR = {"4h": 4 * 60 * 60 * 1000}


def _exchange() -> ccxt.binanceusdm:
    ex = ccxt.binanceusdm({"enableRateLimit": True, "options": {"defaultType": "future"}})
    ex.load_markets()
    return ex


def _to_ms(ts: str) -> int:
    return int(pd.Timestamp(ts).tz_convert("UTC").timestamp() * 1000) if pd.Timestamp(ts).tzinfo \
        else int(pd.Timestamp(ts, tz="UTC").timestamp() * 1000)


def _fetch_ohlcv(ex: ccxt.binanceusdm, symbol: str, since_ms: int) -> pd.DataFrame:
    step = _MS_PER_BAR[TIMEFRAME]
    limit = 1500
    rows: list[list] = []
    cursor = since_ms
    now_ms = ex.milliseconds()
    while cursor < now_ms:
        batch = ex.fetch_ohlcv(symbol, TIMEFRAME, since=cursor, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1][0]
        if last <= cursor:
            break
        cursor = last + step
        time.sleep(ex.rateLimit / 1000.0)
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts")
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


def _fetch_funding(ex: ccxt.binanceusdm, symbol: str, since_ms: int) -> pd.Series:
    rows: list[dict] = []
    cursor = since_ms
    limit = 1000
    now_ms = ex.milliseconds()
    while cursor < now_ms:
        batch = ex.fetch_funding_rate_history(symbol, since=cursor, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]["timestamp"]
        if last <= cursor:
            break
        cursor = last + 1
        time.sleep(ex.rateLimit / 1000.0)
    if not rows:
        return pd.Series(dtype="float64", name="funding")
    df = pd.DataFrame(rows)[["timestamp", "fundingRate"]].drop_duplicates("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    s = df.set_index("timestamp")["fundingRate"].astype(float).sort_index()
    s.name = "funding"
    return s


def _fetch_open_interest(ex: ccxt.binanceusdm, symbol: str, since_ms: int) -> pd.Series:
    """Binance OI history endpoint: max 30d window per call, native 4h supported."""
    step = _MS_PER_BAR[TIMEFRAME]
    window_ms = 30 * 24 * 60 * 60 * 1000  # 30 days
    rows: list[dict] = []
    cursor = since_ms
    now_ms = ex.milliseconds()
    while cursor < now_ms:
        end = min(cursor + window_ms, now_ms)
        try:
            batch = ex.fetch_open_interest_history(
                symbol, timeframe=TIMEFRAME, since=cursor,
                limit=500, params={"endTime": end},
            )
        except Exception:
            batch = []
        if batch:
            rows.extend(batch)
        cursor = end + step
        time.sleep(ex.rateLimit / 1000.0)
    if not rows:
        return pd.Series(dtype="float64", name="open_interest")
    df = pd.DataFrame(rows)
    # ccxt returns 'timestamp' and 'openInterestAmount'
    if "openInterestAmount" in df.columns:
        oi = df["openInterestAmount"]
    elif "openInterestValue" in df.columns:
        oi = df["openInterestValue"]
    else:
        oi = df.get("openInterest", pd.Series(dtype="float64"))
    df = df.assign(oi=oi.astype(float))[["timestamp", "oi"]].drop_duplicates("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    s = df.set_index("timestamp")["oi"].sort_index()
    s.name = "open_interest"
    return s


def fetch_coin(coin: str, refresh: bool = False) -> pd.DataFrame:
    """Fetch one coin's full panel (OHLCV + funding + OI) on the 4H grid."""
    out_path = DATA_RAW / f"{coin}_4h.parquet"
    if out_path.exists() and not refresh:
        return pd.read_parquet(out_path)

    ex = _exchange()
    sym = SYMBOLS[coin]
    since_ms = _to_ms(HISTORY_START)

    ohlcv = _fetch_ohlcv(ex, sym, since_ms)
    funding = _fetch_funding(ex, sym, since_ms)
    oi = _fetch_open_interest(ex, sym, since_ms)

    # Resample funding (8H native) to the OHLCV 4H index by forward-fill.
    df = ohlcv.copy()
    if not funding.empty:
        df["funding"] = funding.reindex(df.index, method="ffill")
    else:
        df["funding"] = np.nan
    if not oi.empty:
        df["open_interest"] = oi.reindex(df.index, method="ffill")
    else:
        df["open_interest"] = np.nan

    df["coin"] = coin
    df.to_parquet(out_path)
    return df


def fetch_all(refresh: bool = False) -> pd.DataFrame:
    """Fetch all coins and return long-form panel aligned to common UTC 4H index."""
    frames: list[pd.DataFrame] = []
    for c in COINS:
        df = fetch_coin(c, refresh=refresh)
        frames.append(df)

    # Intersection of timestamps across all coins for clean cross-sectional panel.
    common = None
    for df in frames:
        idx = df.index
        common = idx if common is None else common.intersection(idx)
    panel = pd.concat([df.loc[common] for df in frames], axis=0)
    panel = panel.reset_index().rename(columns={"ts": "timestamp"})
    panel = panel.sort_values(["timestamp", "coin"]).reset_index(drop=True)
    return panel


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    p = fetch_all(refresh=args.refresh)
    print(p.groupby("coin").size())
    print("rows:", len(p), "timestamps:", p["timestamp"].nunique())

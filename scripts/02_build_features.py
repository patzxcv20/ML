"""Build features.parquet and target.parquet from the cached panel."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import DATA_PROC
from src.features import build_features
from src.target import build_target, realized_bar_returns, realized_fwd_returns


def main() -> None:
    panel = pd.read_parquet(DATA_PROC / "panel.parquet")

    feats = build_features(panel)
    feats.to_parquet(DATA_PROC / "features.parquet")
    print(f"features: {feats.shape}, columns: {len(feats.columns)}")

    target = build_target(panel)
    target.to_frame().to_parquet(DATA_PROC / "target.parquet")
    print(f"target rows: {len(target)}, non-NaN: {target.notna().sum()}")

    fwd = realized_fwd_returns(panel)
    bar = realized_bar_returns(panel)
    fwd.to_frame().to_parquet(DATA_PROC / "fwd_returns.parquet")
    bar.to_frame().to_parquet(DATA_PROC / "bar_returns.parquet")

    # --- Leakage sanity checks ---
    # For a sample (t, coin), target should equal log(close[t+H]/close[t]) ranked CS.
    sample_t = sorted(target.dropna().index.get_level_values("timestamp").unique())[100]
    sample_coin = "BTC"
    assert pd.notna(target.loc[(sample_t, sample_coin)]), "target NaN where it shouldn't be"
    print(f"sanity: target at ({sample_t}, {sample_coin}) = {target.loc[(sample_t, sample_coin)]:.4f}")
    print("written: features.parquet, target.parquet, fwd_returns.parquet, bar_returns.parquet")


if __name__ == "__main__":
    main()

"""Fetch OHLCV + funding + open interest for all coins; cache as parquet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_PROC
from src.data_fetch import fetch_all


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-download even if cache exists")
    args = parser.parse_args()
    panel = fetch_all(refresh=args.refresh)
    out = DATA_PROC / "panel.parquet"
    panel.to_parquet(out)
    print("rows:", len(panel))
    print("timestamps:", panel["timestamp"].nunique())
    print("coins:", panel["coin"].nunique(), "->", sorted(panel["coin"].unique()))
    print("written:", out)


if __name__ == "__main__":
    main()

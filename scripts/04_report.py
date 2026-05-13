"""Compute IC/ICIR/Hit/Sharpe/MDD per model and plot OOS equity curves."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from config import DATA_PROC, OUTPUTS
from src.evaluate import equity_curve, evaluate_predictions


def main() -> None:
    oos_base = pd.read_parquet(OUTPUTS / "oos_base_predictions.parquet")
    oos_ens = pd.read_parquet(OUTPUTS / "oos_ensemble_predictions.parquet")["ensemble"]
    fwd = pd.read_parquet(DATA_PROC / "fwd_returns.parquet")["fwd_ret_24h"]
    bar = pd.read_parquet(DATA_PROC / "bar_returns.parquet")["bar_ret"]

    rows = []
    curves: dict[str, pd.Series] = {}
    for name in list(oos_base.columns):
        pred = oos_base[name].dropna()
        m = evaluate_predictions(pred, fwd, bar)
        m["model"] = name
        rows.append(m)
        curves[name] = equity_curve(pred, bar)

    pred = oos_ens.dropna()
    m = evaluate_predictions(pred, fwd, bar)
    m["model"] = "ensemble"
    rows.append(m)
    curves["ensemble"] = equity_curve(pred, bar)

    table = pd.DataFrame(rows).set_index("model")[["IC", "ICIR", "HitRate", "Sharpe", "MaxDD", "AnnReturn"]]
    table.to_csv(OUTPUTS / "metrics_summary.csv")
    pd.options.display.float_format = "{:.4f}".format
    print("\n=== OOS metrics ===")
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(10, 6))
    for name, eq in curves.items():
        if len(eq):
            ax.plot(eq.index, eq.values, label=name, alpha=0.85)
    ax.set_title("OOS cumulative log-PnL (long-short top/bottom-3)")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Cumulative log return")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUTS / "equity_curves.png", dpi=130)
    print("written: metrics_summary.csv, equity_curves.png")


if __name__ == "__main__":
    main()

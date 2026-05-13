"""Generate outputs/RESULTS.md comparing the three experimental runs.

- v0 quick   → outputs_quick_backup/metrics_summary.csv
- v1 full    → outputs_full_v1/metrics_summary.csv
- v2 Exp 1   → outputs/metrics_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from config import ROOT


CONFIGS = {
    "v0_quick": {
        "label": "v0 (quick smoke)",
        "path": ROOT / "outputs_quick_backup" / "metrics_summary.csv",
        "params": "folds=2, DL_HIDDEN=64, DL_LAYERS=2, DL_DROPOUT=0.2, DL_MAX_EPOCHS=3, DL_PATIENCE=5",
    },
    "v1_full": {
        "label": "v1 (full, original DL)",
        "path": ROOT / "outputs_full_v1" / "metrics_summary.csv",
        "params": "folds=14, DL_HIDDEN=64, DL_LAYERS=2, DL_DROPOUT=0.2, DL_MAX_EPOCHS=30, DL_PATIENCE=5",
    },
    "v2_exp1": {
        "label": "v2 (Exp 1: shrunk DL)",
        "path": ROOT / "outputs" / "metrics_summary.csv",
        "params": "folds=14, DL_HIDDEN=32, DL_LAYERS=1, DL_DROPOUT=0.4, DL_MAX_EPOCHS=30, DL_PATIENCE=2",
    },
}


def _load(p: Path) -> pd.DataFrame | None:
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col="model")
    return df


def _fmt_pct(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x*100:.1f}%"


def _fmt_num(x: float, decimals: int = 3) -> str:
    if pd.isna(x):
        return "n/a"
    return f"{x:.{decimals}f}"


def _metrics_table(versions: dict[str, pd.DataFrame], metric: str) -> str:
    """Build a markdown table of one metric across the three versions."""
    cols = list(versions.keys())
    models = ["arima", "rf", "lstm", "gru", "transformer", "ensemble"]
    headers = ["model"] + [CONFIGS[c]["label"] for c in cols]
    lines = ["| " + " | ".join(headers) + " |"]
    align = "|---" + "|---:" * len(cols) + "|"
    lines.append(align)
    formatter = _fmt_pct if metric in ("MaxDD", "AnnReturn", "HitRate") else _fmt_num
    for m in models:
        row = [m]
        for c in cols:
            df = versions[c]
            if df is not None and m in df.index and metric in df.columns:
                row.append(formatter(df.loc[m, metric]))
            else:
                row.append("n/a")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    versions = {k: _load(v["path"]) for k, v in CONFIGS.items()}
    missing = [k for k, df in versions.items() if df is None]
    if missing:
        print(f"[warn] missing metrics for: {missing} — table will show n/a")

    md_parts: list[str] = []
    md_parts.append("# Stacking Ensemble — Results Summary\n")
    md_parts.append("Long-short top/bottom-3 portfolio on Binance USDⓈ-M perpetuals, "
                    "10 coins, 4H bars, ~3 years history (Apr 2023 → May 2026), "
                    "70/30 in-sample / out-of-sample split.\n")

    md_parts.append("## Experiment configurations\n")
    for k, v in CONFIGS.items():
        md_parts.append(f"- **{v['label']}** — `{v['params']}`")
    md_parts.append("")

    metrics_to_show = [
        ("IC", "Mean Spearman IC (higher is better)"),
        ("ICIR", "Annualized IC information ratio (higher is better)"),
        ("HitRate", "Long-leg fwd-return > short-leg fwd-return (>50% is better)"),
        ("Sharpe", "Annualized Sharpe of long-short PnL (higher is better)"),
        ("MaxDD", "Max drawdown (closer to 0 is better)"),
        ("AnnReturn", "Annualized log return (higher is better)"),
    ]
    md_parts.append("## Per-metric comparison\n")
    for metric, desc in metrics_to_show:
        md_parts.append(f"### {metric} — {desc}\n")
        md_parts.append(_metrics_table(versions, metric))
        md_parts.append("")

    md_parts.append("## Δ Sharpe (v2 − v1)\n")
    md_parts.append("Positive numbers mean Exp 1 improved over v1 on that learner.\n")
    v1, v2 = versions["v1_full"], versions["v2_exp1"]
    if v1 is not None and v2 is not None:
        delta_lines = ["| model | v1 Sharpe | v2 Sharpe | Δ |", "|---|---:|---:|---:|"]
        for m in ["arima", "rf", "lstm", "gru", "transformer", "ensemble"]:
            if m in v1.index and m in v2.index:
                a, b = v1.loc[m, "Sharpe"], v2.loc[m, "Sharpe"]
                d = b - a
                delta_lines.append(f"| {m} | {a:.3f} | {b:.3f} | {d:+.3f} |")
        md_parts.append("\n".join(delta_lines))
    md_parts.append("")

    md_parts.append("## Notes\n")
    md_parts.append(
        "- **No leakage**: 70/30 split is strict; OOF predictions come from walk-forward CV "
        "*inside* the 70% IS window only; OOS predictions come from base learners refit on the "
        "full 70% IS window.\n"
        "- **Universe**: BTC, ETH, BNB, SOL, XRP, DOGE, ADA, AVAX, LINK, DOT.\n"
        "- **Target**: cross-sectional rank of forward 24H log return, standardized to ~[-1, 1].\n"
        "- **Portfolio**: equal-weight long top-3 / short bottom-3, rebalance every 4H, "
        "stacked-position approach (1/6 exposure per overlapping 24H decision).\n"
        "- **Meta-learner input**: OOF base predictions only (strict stacking).\n"
        "- ARIMA + RF metrics are unchanged across v1/v2 since neither depends on DL hyperparams.\n"
    )

    out = ROOT / "outputs" / "RESULTS.md"
    out.write_text("\n".join(md_parts), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

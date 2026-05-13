# Stacking Ensemble — Results Summary

Long-short top/bottom-3 portfolio on Binance USDⓈ-M perpetuals, 10 coins, 4H bars, ~3 years history (Apr 2023 → May 2026), 70/30 in-sample / out-of-sample split.

## Experiment configurations

- **v0 (quick smoke)** — `folds=2, DL_HIDDEN=64, DL_LAYERS=2, DL_DROPOUT=0.2, DL_MAX_EPOCHS=3, DL_PATIENCE=5`
- **v1 (full, original DL)** — `folds=14, DL_HIDDEN=64, DL_LAYERS=2, DL_DROPOUT=0.2, DL_MAX_EPOCHS=30, DL_PATIENCE=5`
- **v2 (Exp 1: shrunk DL)** — `folds=14, DL_HIDDEN=32, DL_LAYERS=1, DL_DROPOUT=0.4, DL_MAX_EPOCHS=30, DL_PATIENCE=2`

## Per-metric comparison

### IC — Mean Spearman IC (higher is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | -0.011 | -0.011 | -0.011 |
| rf | 0.056 | 0.056 | 0.056 |
| lstm | 0.025 | 0.015 | 0.018 |
| gru | 0.017 | -0.004 | 0.021 |
| transformer | 0.041 | -0.024 | 0.026 |
| ensemble | 0.025 | 0.034 | 0.059 |

### ICIR — Annualized IC information ratio (higher is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | -0.617 | -0.617 | -0.617 |
| rf | 2.611 | 2.611 | 2.611 |
| lstm | 1.190 | 0.786 | 0.947 |
| gru | 0.916 | -0.225 | 1.117 |
| transformer | 2.094 | -1.336 | 1.364 |
| ensemble | 1.219 | 1.682 | 2.916 |

### HitRate — Long-leg fwd-return > short-leg fwd-return (>50% is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | 49.1% | 49.1% | 49.1% |
| rf | 58.5% | 58.5% | 58.5% |
| lstm | 54.7% | 54.1% | 54.2% |
| gru | 55.4% | 53.8% | 52.5% |
| transformer | 54.1% | 46.0% | 53.0% |
| ensemble | 54.8% | 54.8% | 56.2% |

### Sharpe — Annualized Sharpe of long-short PnL (higher is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | -0.021 | -0.021 | -0.021 |
| rf | 2.756 | 2.756 | 2.756 |
| lstm | 1.810 | 1.016 | 1.103 |
| gru | 1.468 | 0.572 | 0.745 |
| transformer | 1.586 | -0.977 | 1.991 |
| ensemble | 1.384 | 1.082 | 2.055 |

### MaxDD — Max drawdown (closer to 0 is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | -11.5% | -11.5% | -11.5% |
| rf | -18.2% | -18.2% | -18.2% |
| lstm | -14.1% | -30.9% | -26.7% |
| gru | -18.5% | -21.2% | -22.9% |
| transformer | -13.1% | -28.2% | -15.3% |
| ensemble | -18.3% | -33.4% | -23.3% |

### AnnReturn — Annualized log return (higher is better)

| model | v0 (quick smoke) | v1 (full, original DL) | v2 (Exp 1: shrunk DL) |
|---|---:|---:|---:|
| arima | -0.3% | -0.3% | -0.3% |
| rf | 81.9% | 81.9% | 81.9% |
| lstm | 50.7% | 29.8% | 30.0% |
| gru | 37.1% | 15.0% | 19.2% |
| transformer | 53.5% | -25.3% | 54.7% |
| ensemble | 36.9% | 25.9% | 54.1% |

## Δ Sharpe (v2 − v1)

Positive numbers mean Exp 1 improved over v1 on that learner.

| model | v1 Sharpe | v2 Sharpe | Δ |
|---|---:|---:|---:|
| arima | -0.021 | -0.021 | +0.000 |
| rf | 2.756 | 2.756 | +0.000 |
| lstm | 1.016 | 1.103 | +0.087 |
| gru | 0.572 | 0.745 | +0.174 |
| transformer | -0.977 | 1.991 | +2.968 |
| ensemble | 1.082 | 2.055 | +0.973 |

## Notes

- **No leakage**: 70/30 split is strict; OOF predictions come from walk-forward CV *inside* the 70% IS window only; OOS predictions come from base learners refit on the full 70% IS window.
- **Universe**: BTC, ETH, BNB, SOL, XRP, DOGE, ADA, AVAX, LINK, DOT.
- **Target**: cross-sectional rank of forward 24H log return, standardized to ~[-1, 1].
- **Portfolio**: equal-weight long top-3 / short bottom-3, rebalance every 4H, stacked-position approach (1/6 exposure per overlapping 24H decision).
- **Meta-learner input**: OOF base predictions only (strict stacking).
- ARIMA + RF metrics are unchanged across v1/v2 since neither depends on DL hyperparams.

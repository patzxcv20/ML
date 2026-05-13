# ML — Crypto Stacking-Ensemble Pipeline

Stacking-ensemble pipeline that forecasts 24-hour forward returns for 10 USDⓈ-M perpetual futures on 4-hour bars, then constructs a long-short top-N / bottom-N portfolio.

- **Base learners:** ARIMA, Random Forest, LSTM, GRU, Transformer
- **Meta-learner:** XGBoost on out-of-fold base predictions
- **Validation:** walk-forward CV inside the in-sample period (70/30 IS/OOS split)
- **Universe:** BTC, ETH, BNB, SOL, XRP, DOGE, ADA, AVAX, LINK, DOT

All knobs (universe, timeframe, horizon, hyperparameters) live in `config.py`.

## Project layout

```
config.py              # central configuration
requirements.txt
src/
  data_fetch.py        # ccxt OHLCV + open-interest fetch
  features.py          # return / OI lookback features
  target.py            # forward-return target construction
  splits.py            # walk-forward CV splits
  base_learners/       # ARIMA, RF, LSTM, GRU, Transformer
  stacking.py          # base-learner OOF training driver
  meta_learner.py      # XGBoost meta-learner
  portfolio.py         # top-N / bottom-N long-short construction
  evaluate.py          # metrics + equity curves
scripts/
  01_fetch_data.py
  02_build_features.py
  03_run_stacking.py
  04_report.py
  05_predict_from_saved.py
  06_write_report_md.py
outputs/               # latest run: metrics, predictions, saved models, RESULTS.md
```

`data/` is gitignored — regenerate it locally with script 01.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. PyTorch is used for the sequence models; install a CUDA build if you want GPU training.

## Run the pipeline

```bash
python scripts/01_fetch_data.py           # fetch 4H bars from Binance via ccxt -> data/raw/
python scripts/02_build_features.py       # build features + targets -> data/processed/
python scripts/03_run_stacking.py         # train base learners + meta-learner (walk-forward CV)
python scripts/04_report.py               # metrics summary + equity curves
python scripts/06_write_report_md.py      # render outputs/RESULTS.md
```

To predict without retraining, reuse saved models in `outputs/models/`:

```bash
python scripts/05_predict_from_saved.py
```

## Latest results

See [`outputs/RESULTS.md`](outputs/RESULTS.md) for the most recent run's metrics and equity curves.

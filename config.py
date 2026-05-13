"""Central configuration for the stacking-ensemble pipeline."""
from __future__ import annotations

from pathlib import Path

# --- Universe and market ---
COINS = ["BTC", "ETH", "BNB", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "DOT"]
SYMBOLS = {c: f"{c}/USDT:USDT" for c in COINS}  # ccxt USDⓈ-M perp symbols
TIMEFRAME = "4h"
BARS_PER_DAY = 6
BARS_PER_YEAR = BARS_PER_DAY * 365

# --- History window ---
HISTORY_START = "2023-04-01T00:00:00Z"  # ~3 years of 4H bars

# --- Forecast horizon ---
FORWARD_BARS = 6  # 24H = 6 x 4H bars

# --- Train/test split ---
IS_FRACTION = 0.70

# --- Walk-forward CV (inside in-sample only) ---
WF_INITIAL_TRAIN_BARS = 2190  # ~365 days
WF_TEST_BARS = 180            # ~30 days
WF_STEP_BARS = 180            # non-overlapping test windows

# --- Sequence model hyperparams ---
# v2 (Exp 1): shrink DL capacity to combat overfit observed in v1 full run.
SEQ_LEN = 48
DL_HIDDEN = 32       # was 64
DL_LAYERS = 1        # was 2
DL_DROPOUT = 0.4     # was 0.2
DL_LR = 1e-3
DL_BATCH = 256
DL_MAX_EPOCHS = 30
DL_PATIENCE = 2      # was 5 — stop earlier
DL_VAL_TAIL = 0.10   # last 10% of train fold reserved as val for early stopping

TRANSFORMER_NHEAD = 4
TRANSFORMER_FFN = 128

# --- RF hyperparams ---
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = 10
RF_MIN_LEAF = 50

# --- XGB meta-learner hyperparams ---
XGB_N_ESTIMATORS = 300
XGB_MAX_DEPTH = 4
XGB_LR = 0.05
XGB_SUBSAMPLE = 0.8
XGB_COLSAMPLE = 0.8
XGB_LAMBDA = 1.0

# --- Portfolio ---
TOP_N = 3
BOTTOM_N = 3

# --- Reproducibility ---
SEED = 42

# --- Paths ---
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
MODELS_DIR = OUTPUTS / "models"
for _p in (DATA_RAW, DATA_PROC, OUTPUTS, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Base feature column groups (used by features.py and seq_dataset.py)
RETURN_LOOKBACKS = [1, 3, 6, 18, 42]  # 4H, 12H, 24H, 72H, ~1w (42*4H=168H)
OI_LOOKBACKS = [1, 6, 24]

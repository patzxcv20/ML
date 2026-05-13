"""Shared PyTorch Dataset + trainer scaffolding for sequence base learners."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

import config
from config import (
    COINS,
    DL_BATCH,
    DL_LR,
    DL_PATIENCE,
    DL_VAL_TAIL,
    SEED,
    SEQ_LEN,
)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class _Scaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / np.where(self.std > 1e-8, self.std, 1.0)


class SeqDataset(Dataset):
    """Per-coin sequences of length SEQ_LEN ending at each sample timestamp."""

    def __init__(
        self,
        features: pd.DataFrame,
        target: pd.Series | None,
        sample_ts: pd.DatetimeIndex,
        feature_cols: list[str],
        scaler: _Scaler | None,
        seq_len: int = SEQ_LEN,
    ) -> None:
        self.seq_len = seq_len
        self.feature_cols = feature_cols
        self.scaler = scaler

        self.coin_feats: dict[str, np.ndarray] = {}
        self.coin_ts: dict[str, pd.DatetimeIndex] = {}
        for coin in COINS:
            try:
                sub = features.xs(coin, level="coin").sort_index()
            except KeyError:
                continue
            arr = sub[feature_cols].astype(float).fillna(0.0).to_numpy()
            if scaler is not None:
                arr = scaler.transform(arr)
            self.coin_feats[coin] = arr.astype(np.float32)
            self.coin_ts[coin] = sub.index

        sample_set = set(pd.DatetimeIndex(sample_ts))
        self.samples: list[tuple[str, int, pd.Timestamp, float]] = []
        for coin, ts_idx in self.coin_ts.items():
            arr = self.coin_feats[coin]
            for i, t in enumerate(ts_idx):
                if i < seq_len - 1:
                    continue
                if t not in sample_set:
                    continue
                y_val = np.nan
                if target is not None:
                    try:
                        y_val = float(target.loc[(t, coin)])
                    except (KeyError, ValueError):
                        y_val = np.nan
                    if not np.isfinite(y_val):
                        continue
                self.samples.append((coin, i, t, y_val))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        coin, i, t, y = self.samples[idx]
        seq = self.coin_feats[coin][i - self.seq_len + 1 : i + 1]
        x = torch.from_numpy(seq)
        return x, torch.tensor(y, dtype=torch.float32), coin, t


def _collate(batch):
    xs = torch.stack([b[0] for b in batch], dim=0)
    ys = torch.stack([b[1] for b in batch], dim=0)
    coins = [b[2] for b in batch]
    ts = [b[3] for b in batch]
    return xs, ys, coins, ts


def fit_scaler(features: pd.DataFrame, train_ts: pd.DatetimeIndex, feature_cols: list[str]) -> _Scaler:
    rows = features.loc[features.index.get_level_values("timestamp").isin(train_ts), feature_cols]
    arr = rows.astype(float).to_numpy()
    arr = np.where(np.isfinite(arr), arr, np.nan)
    mean = np.nanmean(arr, axis=0)
    std = np.nanstd(arr, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std), std, 1.0)
    return _Scaler(mean=mean, std=std)


def _split_val_tail(train_ts: pd.DatetimeIndex, frac: float) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    ts = pd.DatetimeIndex(sorted(set(train_ts)))
    cut = max(1, int(len(ts) * (1.0 - frac)))
    return ts[:cut], ts[cut:]


def train_sequence_model(
    model: torch.nn.Module,
    features: pd.DataFrame,
    target: pd.Series,
    train_ts: pd.DatetimeIndex,
    feature_cols: list[str],
    warm_state: dict | None = None,
) -> tuple[torch.nn.Module, _Scaler]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    dev = device()
    model = model.to(dev)
    if warm_state is not None:
        try:
            model.load_state_dict(warm_state)
        except Exception:
            pass

    scaler = fit_scaler(features, train_ts, feature_cols)
    tr_ts, val_ts = _split_val_tail(train_ts, DL_VAL_TAIL)
    train_ds = SeqDataset(features, target, tr_ts, feature_cols, scaler)
    val_ds = SeqDataset(features, target, val_ts, feature_cols, scaler)
    if len(train_ds) == 0:
        return model, scaler

    train_loader = DataLoader(train_ds, batch_size=DL_BATCH, shuffle=True, collate_fn=_collate, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=DL_BATCH, shuffle=False, collate_fn=_collate) if len(val_ds) > 0 else None

    opt = torch.optim.AdamW(model.parameters(), lr=DL_LR, weight_decay=1e-5)
    loss_fn = torch.nn.MSELoss()

    best_val = float("inf")
    best_state: dict | None = None
    bad = 0
    for epoch in range(config.DL_MAX_EPOCHS):
        model.train()
        for xb, yb, _c, _t in train_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad()
            pred = model(xb).squeeze(-1)
            loss = loss_fn(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if val_loader is None:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            continue

        model.eval()
        v_losses = []
        with torch.no_grad():
            for xb, yb, _c, _t in val_loader:
                xb = xb.to(dev)
                yb = yb.to(dev)
                pred = model(xb).squeeze(-1)
                v_losses.append(loss_fn(pred, yb).item() * len(yb))
        v_loss = sum(v_losses) / max(1, len(val_ds))
        if v_loss + 1e-6 < best_val:
            best_val = v_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= DL_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, scaler


def predict_sequence_model(
    model: torch.nn.Module,
    features: pd.DataFrame,
    test_ts: pd.DatetimeIndex,
    feature_cols: list[str],
    scaler: _Scaler,
    name: str,
) -> pd.Series:
    dev = device()
    model = model.to(dev)
    model.eval()
    ds = SeqDataset(features, target=None, sample_ts=test_ts, feature_cols=feature_cols, scaler=scaler)
    if len(ds) == 0:
        return pd.Series(dtype="float64", name=name)
    loader = DataLoader(ds, batch_size=DL_BATCH, shuffle=False, collate_fn=_collate)
    preds: list[float] = []
    coins: list[str] = []
    ts_list: list[pd.Timestamp] = []
    with torch.no_grad():
        for xb, _yb, cs, ts in loader:
            xb = xb.to(dev)
            p = model(xb).squeeze(-1).detach().cpu().numpy()
            preds.extend(p.tolist())
            coins.extend(cs)
            ts_list.extend(ts)
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(ts_list), coins], names=["timestamp", "coin"])
    return pd.Series(preds, index=idx, name=name).sort_index()


def get_state(model: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_torch_learner(
    directory,
    name: str,
    model: torch.nn.Module,
    scaler: _Scaler,
    feature_cols: list[str],
) -> None:
    """Persist a fitted DL learner: state_dict + scaler + feature columns."""
    import pickle
    from pathlib import Path
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(get_state(model), d / f"{name}.pt")
    with open(d / f"{name}_meta.pkl", "wb") as f:
        pickle.dump(
            {"scaler_mean": scaler.mean, "scaler_std": scaler.std, "feature_cols": feature_cols},
            f,
        )


def load_torch_learner(
    directory,
    name: str,
    build_model_fn,
) -> tuple[torch.nn.Module, _Scaler, list[str]]:
    """Inverse of save_torch_learner. `build_model_fn(n_features)` returns the net."""
    import pickle
    from pathlib import Path
    d = Path(directory)
    with open(d / f"{name}_meta.pkl", "rb") as f:
        meta = pickle.load(f)
    feature_cols = list(meta["feature_cols"])
    scaler = _Scaler(mean=meta["scaler_mean"], std=meta["scaler_std"])
    model = build_model_fn(len(feature_cols))
    state = torch.load(d / f"{name}.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, scaler, feature_cols

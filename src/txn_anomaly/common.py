"""Shared paths, time splits and logging."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from .data import load

FEATURES = Path("data/cache/features.parquet")
SCORES = Path("data/cache/anomaly_scores.parquet")


def scores_path(train_end: int) -> Path:
    return SCORES if train_end == TRAIN_END else SCORES.with_name(f"anomaly_scores_t{train_end}.parquet")
TRAIN_END, VALID_END = 120, 150  # days: train <= 120 < valid <= 150 < test


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_features() -> pd.DataFrame:
    if not FEATURES.exists():
        F.build(load()).to_parquet(FEATURES)
    return pd.read_parquet(FEATURES)


def splits(df: pd.DataFrame, train_end: int = TRAIN_END):
    """Time-ordered train / validation / test masks (no shuffling across time). Test is fixed."""
    d = df["day"].to_numpy()
    return d <= train_end, (d > train_end) & (d <= VALID_END), d > VALID_END


def percentile_of(ref, s):
    """Share of reference scores below each score (a fixed, past-only percentile scale)."""
    ref = np.sort(ref)
    return np.searchsorted(ref, s) / len(ref)

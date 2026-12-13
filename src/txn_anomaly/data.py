"""Load the IEEE-CIS (Vesta) labelled training data and cache it as parquet."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
CACHE = Path("data/cache/train.parquet")


def load(raw: Path = RAW, cache: Path = CACHE) -> pd.DataFrame:
    """Labelled transactions joined with identity data, sorted by time.

    Only the competition's train files carry labels, so all splits come from them.
    """
    if cache.exists():
        return pd.read_parquet(cache)
    tx = pd.read_csv(raw / "train_transaction.csv")
    idn = pd.read_csv(raw / "train_identity.csv")
    df = tx.merge(idn, on="TransactionID", how="left")
    for c in df.columns:
        if df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("category")  # pandas 3 reads text as "str", which LightGBM rejects
    df = df.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache)
    return df

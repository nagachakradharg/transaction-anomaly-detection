"""Stage 1: autoencoder and Isolation Forest anomaly scores, cross-fitted and cached.

Runs in its own process. PyTorch and LightGBM each ship an OpenMP runtime, and loading both
in one process segfaults on macOS, so run.py calls this module as a subprocess.

Usage: uv run python -m txn_anomaly.anomaly [--train-end 120]
"""
import torch  # import before scikit-learn so PyTorch's OpenMP runtime loads first
from torch import nn

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from . import features as F
from .common import TRAIN_END, load_features, log, percentile_of, scores_path, splits

SEED = 7

UNSUP_NUMERIC = F.UNSUP_NUMERIC
PRODUCTS = list("WCHRS")


def unsup_matrix(df: pd.DataFrame) -> np.ndarray:
    x = df[UNSUP_NUMERIC].astype(np.float32).to_numpy()
    onehot = np.stack([(df["ProductCD"] == p).to_numpy(np.float32) for p in PRODUCTS], axis=1)
    return np.hstack([x, onehot])


class _AE(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 16), nn.ReLU(),
            nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, d),
        )

    def forward(self, x):
        return self.net(x)


class AnomalyScorer:
    """Autoencoder trained on known-good transactions plus an Isolation Forest.

    The autoencoder is semi-supervised (fit on legitimate rows only). The Isolation Forest
    is fully unsupervised (fit on all rows). Both share one preprocessing pipeline.
    """

    def __init__(self, epochs: int = 8, device: str | None = None):
        self.epochs = epochs
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        # Gaussianize continuous columns only. Quantile-transforming 0/1 columns (missing flags,
        # product one-hots) maps them to +-5 and lets them dominate reconstruction error.
        num = list(range(len(UNSUP_NUMERIC)))
        self.prep = ColumnTransformer([
            ("num", make_pipeline(
                SimpleImputer(strategy="median"),
                QuantileTransformer(output_distribution="normal", subsample=200_000, random_state=SEED),
            ), num),
            ("missing", MissingIndicator(features="all"), num),
            ("product", "passthrough", list(range(len(num), len(num) + len(PRODUCTS)))),
        ])

    def fit(self, df: pd.DataFrame, legit: np.ndarray):
        x = self.prep.fit_transform(unsup_matrix(df)).astype(np.float32)
        self.iforest = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(x)
        torch.manual_seed(SEED)
        self.ae = _AE(x.shape[1]).to(self.device)
        opt = torch.optim.Adam(self.ae.parameters(), lr=1e-3)
        xt = torch.from_numpy(x[legit])
        for _ in range(self.epochs):
            for idx in torch.randperm(len(xt)).split(1024):
                batch = xt[idx].to(self.device)
                loss = ((self.ae(batch) - batch) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.feature_names = UNSUP_NUMERIC + [f"{c}_missing" for c in UNSUP_NUMERIC] + [f"product_{p}" for p in PRODUCTS]
        return self

    def errors(self, df: pd.DataFrame) -> np.ndarray:
        """Per-feature squared reconstruction error (used for reason codes)."""
        x = self.prep.transform(unsup_matrix(df)).astype(np.float32)
        out = []
        self.ae.eval()
        with torch.no_grad():
            for chunk in np.array_split(x, max(1, len(x) // 50_000)):
                xb = torch.from_numpy(chunk).to(self.device)
                out.append(((self.ae(xb) - xb) ** 2).cpu().numpy())
        return np.vstack(out)

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        x = self.prep.transform(unsup_matrix(df)).astype(np.float32)
        return pd.DataFrame({
            "ae_score": self.errors(df).mean(axis=1),
            "if_score": -self.iforest.score_samples(x),
        }, index=df.index)


def anomaly_scores(df, tr, folds=2):
    """Cross-fitted anomaly scores: train rows are scored by models that never saw them."""
    scores = pd.DataFrame(np.nan, index=df.index, columns=["ae_score", "if_score"])
    rest = np.zeros((int((~tr).sum()), 2))
    fold = df["uid"].to_numpy() % folds  # split by customer so no one is in both halves
    for k in range(folds):
        fit_rows = tr & (fold != k)
        log(f"anomaly fold {k}: fitting on {fit_rows.sum():,} rows")
        sc = AnomalyScorer().fit(df[fit_rows], legit=(df.loc[fit_rows, "isFraud"] == 0).to_numpy())
        scores.loc[tr & (fold == k)] = sc.score(df[tr & (fold == k)]).to_numpy()
        rest += sc.score(df[~tr]).to_numpy() / folds
    scores.loc[~tr] = rest
    ref = scores[tr]
    scores["hybrid_score"] = (
        percentile_of(ref["ae_score"], scores["ae_score"]) + percentile_of(ref["if_score"], scores["if_score"])
    ) / 2
    return scores



def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-end", type=int, default=TRAIN_END)
    args = ap.parse_args()
    df = load_features()
    tr, _, _ = splits(df, args.train_end)
    scores = anomaly_scores(df, tr)
    out = scores_path(args.train_end)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(out)
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

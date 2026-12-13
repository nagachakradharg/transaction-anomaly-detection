"""Interpretable-model experiment: how close can a compact model of readable features get?

Vesta ships 339 anonymized V columns plus C, D and id columns whose meaning is undisclosed.
A bank's model-risk team has to explain every input, so this compares a compact model of
named raw fields, with and without the engineered behavioral and graph features, against the
full 448-column model. Results are merged into results/metrics.json under "interpretable".

Usage: uv run python -m txn_anomaly.compact
"""
import json
import time
from pathlib import Path

from . import features as F
from .common import load_features, log, splits
from .models import fit_lgbm
from .run import calibrate, evaluate

RAW_NAMED = [
    "TransactionAmt", "amt_log", "amt_cents", "hour", "weekday", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1",
    "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo",
]


def main(budget: float = 0.02):
    df = load_features()
    tr, va, te = splits(df)
    y, amt = df["isFraud"].to_numpy(), df["TransactionAmt"].to_numpy()
    sets = {
        "Named raw fields": RAW_NAMED,
        "Named raw + Behavioral": RAW_NAMED + F.BEHAVIORAL,
        "Named raw + Behavioral + Graph": RAW_NAMED + F.BEHAVIORAL + F.GRAPH,
    }
    out = {}
    for name, cols in sets.items():
        t0 = time.time()
        m = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va])
        s_va, s_te = m.predict_proba(df.loc[va, cols])[:, 1], m.predict_proba(df.loc[te, cols])[:, 1]
        r = evaluate(y[te], s_te, amt[te], calibrate(y[va], s_va, budget))
        r.update(n_features=len(cols), trees=int(m.best_iteration_), fit_seconds=round(time.time() - t0))
        out[name] = r
        log(f"compact {name}: {r}")
    path = Path("results/metrics.json")
    res = json.loads(path.read_text())
    res["interpretable"] = out
    path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

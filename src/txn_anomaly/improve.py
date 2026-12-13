"""Version 2: five improvements over the baseline in run.py, each measured on the same test period.

1. Recent training data: move the train cutoff from day 120 to day 135 (validation shrinks to
   days 136 to 150, test is unchanged).
2. Customer aggregates: past-only customer history of Vesta's columns (features.AGG).
3. Amount-weighted training: frauds weighted by sqrt(amount), so large frauds count more.
4. Split alert stream: most of the review budget goes to LightGBM, a slice goes to the anomaly
   detectors' top scores among transactions LightGBM did not flag. Measured on all fraud and on
   fraud hidden from training.
5. Cost-based tiers: auto-block above a 90%-precision threshold, review when expected loss
   (calibrated fraud probability x amount) exceeds the review cost, approve the rest.

Writes results/metrics_v2.json. Usage: uv run python -m txn_anomaly.improve [--stream-only]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import precision_recall_curve

from . import features as F
from .common import load_features, log, scores_path, splits
from .models import fit_lgbm
from .run import calibrate, evaluate, reason_codes

OUT = Path("results/metrics_v2.json")
TRAIN_END = 135
BUDGET = 0.02
SHARES = [0.0025, 0.005]  # slice of the 2% budget given to the anomaly stream
REVIEW_COST = 10.0  # illustrative cost of one analyst review, USD
FALSE_DECLINE_COST = 25.0  # illustrative cost of blocking a good customer (support, churn), USD
BLOCK_PRECISION = 0.90


def fraud_weights(y, amt, median):
    """sqrt(amount / median fraud amount) for frauds, clipped and scaled to mean 1. Legit rows get 1."""
    w = np.ones(len(y))
    f = y == 1
    wf = np.clip(np.sqrt(amt[f] / median), 0.3, 5.0)
    w[f] = wf / wf.mean()
    return w


def daily_top(score, day, share, exclude=None):
    """Flag the top `share` of each day's transactions by score (a daily review queue).

    Uses only same-day data, so it holds its alert rate even when the score distribution
    drifts. A threshold fixed on the validation month did not: anomaly scores drifted and it
    flagged 3.6% of test traffic instead of 2%.
    """
    flag = np.zeros(len(score), bool)
    exclude = np.zeros(len(score), bool) if exclude is None else exclude
    for d in np.unique(day):
        today = day == d
        k = int(round(share * today.sum()))
        idx = np.where(today & ~exclude)[0]
        if k and len(idx):
            flag[idx[np.argsort(-score[idx])[:k]]] = True
    return flag


def stream_flags(lgb_va, lgb_te, an_te, day_te, share):
    """LightGBM takes BUDGET - share of traffic (threshold from validation, its alert rate holds).
    The anomaly score takes the top `share` of each day among transactions LightGBM did not flag."""
    flag = lgb_te >= np.quantile(lgb_va, 1 - (BUDGET - share))
    return flag if share == 0 else flag | daily_top(an_te, day_te, share, exclude=flag)


def flag_stats(flag, y, amt, hidden=None):
    y = y.astype(bool)
    out = {
        "alert_rate": flag.mean(), "precision": (flag & y).sum() / max(flag.sum(), 1),
        "recall": (flag & y).sum() / y.sum(), "dollar_recall": amt[flag & y].sum() / amt[y].sum(),
    }
    if hidden is not None:
        out["hidden_recall"] = flag[hidden].mean()
    return {k: round(float(v), 4) for k, v in out.items()}


def tiers(s_va, y_va, s_te, y_te, amt_te, review_flag_2pct):
    """Block / review / approve, with thresholds from validation, and the cost of each policy."""
    iso = IsotonicRegression(out_of_bounds="clip").fit(s_va, y_va)
    p_te = iso.predict(s_te)
    p, _, t = precision_recall_curve(y_va, s_va)
    ok = p[:-1] >= BLOCK_PRECISION
    t_block = float(t[ok].min()) if ok.any() else np.inf
    block = s_te >= t_block
    review = ~block & (p_te * amt_te >= REVIEW_COST)
    y = y_te.astype(bool)

    def cost(blocked, reviewed):
        lost = amt_te[y & ~blocked & ~reviewed].sum()  # assumes reviewers catch every fraud they see
        return {
            "fraud_dollars_lost": round(float(lost), 0), "reviews": int(reviewed.sum()),
            "false_declines": int((blocked & ~y).sum()),
            "total_cost": round(float(lost + REVIEW_COST * reviewed.sum() + FALSE_DECLINE_COST * (blocked & ~y).sum()), 0),
        }

    none = np.zeros(len(y), bool)
    return {
        "assumptions": {"review_cost": REVIEW_COST, "false_decline_cost": FALSE_DECLINE_COST,
                        "block_precision_target": BLOCK_PRECISION, "reviewers_catch_all_reviewed_fraud": True},
        "tiers": {
            "block": {"share": round(float(block.mean()), 4), "precision": round(float(y[block].mean()), 4) if block.any() else None,
                      "fraud_dollars": round(float(amt_te[block & y].sum()), 0)},
            "review": {"share": round(float(review.mean()), 4), "precision": round(float(y[review].mean()), 4) if review.any() else None,
                       "fraud_dollars": round(float(amt_te[review & y].sum()), 0)},
            "approve": {"share": round(float((~block & ~review).mean()), 4),
                        "fraud_dollars": round(float(amt_te[~block & ~review & y].sum()), 0)},
        },
        "cost": {
            "no_model": cost(none, none),
            "review_top_2pct": cost(none, review_flag_2pct),
            "cost_based_tiers": cost(block, review),
        },
    }


def run_split_stream(res, df, tr, va, te, y, amt, pred):
    """4. LightGBM plus an anomaly slice of the same 2% budget, on all fraud and on hidden fraud."""
    _, cols, s_va, s_te = pred
    an_te, day_te = df.loc[te, "hybrid_score"].to_numpy(), df.loc[te, "day"].to_numpy()
    shares = [0.0] + SHARES
    res["split_stream"] = {"all_fraud": {f"anomaly share {s:.2%}": flag_stats(stream_flags(s_va, s_te, an_te, day_te, s), y[te], amt[te])
                                         for s in shares}}
    res["split_stream"]["all_fraud"]["anomaly only (daily top 2%)"] = flag_stats(daily_top(an_te, day_te, BUDGET), y[te], amt[te])
    log(f"split stream, all fraud: {res['split_stream']['all_fraud']}")
    res["split_stream"]["hidden_fraud"] = {}
    for p in "CHRS":
        hidden = (df.ProductCD == p).to_numpy() & (y == 1)
        trp, vap = tr & ~hidden, va & ~hidden
        mm = fit_lgbm(df.loc[trp, cols], y[trp], df.loc[vap, cols], y[vap], {"learning_rate": 0.1})
        hs_va, hs_te = mm.predict_proba(df.loc[vap, cols])[:, 1], mm.predict_proba(df.loc[te, cols])[:, 1]
        row = {"hidden_fraud_in_test": int(hidden[te].sum())}
        for s in shares:
            row[f"anomaly share {s:.2%}"] = flag_stats(stream_flags(hs_va, hs_te, an_te, day_te, s), y[te], amt[te], hidden=hidden[te])
        row["anomaly only (daily top 2%)"] = flag_stats(daily_top(an_te, day_te, BUDGET), y[te], amt[te], hidden=hidden[te])
        res["split_stream"]["hidden_fraud"][p] = row
        log(f"split stream, hidden {p}: {row}")
        OUT.write_text(json.dumps(res, indent=2))


def main():
    df = load_features()
    _, _, te = splits(df)
    tr, va, _ = splits(df, TRAIN_END)
    sp = scores_path(TRAIN_END)
    if not sp.exists():
        subprocess.run([sys.executable, "-m", "txn_anomaly.anomaly", "--train-end", str(TRAIN_END)], check=True)
    df = pd.concat([df, pd.read_parquet(sp)], axis=1)
    y, amt = df["isFraud"].to_numpy(), df["TransactionAmt"].to_numpy(np.float64)
    base = F.base_columns(df.drop(columns=["ae_score", "if_score", "hybrid_score"]))
    v1, v2 = base + F.BEHAVIORAL + F.GRAPH, base + F.BEHAVIORAL + F.GRAPH + F.AGG
    median_fraud = np.median(amt[tr & (y == 1)])
    w_tr, w_va = fraud_weights(y[tr], amt[tr], median_fraud), fraud_weights(y[va], amt[va], median_fraud)

    res = {"train_end_day": TRAIN_END, "budget": BUDGET,
           "baseline_v1": json.loads(Path("results/metrics.json").read_text())["supervised"]["+ Behavioral + Graph"],
           "steps": {}}
    runs = {
        "1. Recent training data": (v1, None),
        "2. + Customer aggregates": (v2, None),
        "3. + Amount-weighted training": (v2, "amount"),
    }
    preds = {}
    if "--stream-only" in sys.argv:
        res = json.loads(OUT.read_text())
        cols = runs["2. + Customer aggregates"][0]
        m = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va])
        preds["2. + Customer aggregates"] = (m, cols, m.predict_proba(df.loc[va, cols])[:, 1], m.predict_proba(df.loc[te, cols])[:, 1])
        log("retrained model 2")
        run_split_stream(res, df, tr, va, te, y, amt, preds["2. + Customer aggregates"])
        log("done")
        return
    for name, (cols, weighting) in runs.items():
        t0 = time.time()
        kw = {"w": w_tr, "w_va": w_va} if weighting else {}
        m = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va], **kw)
        s_va, s_te = m.predict_proba(df.loc[va, cols])[:, 1], m.predict_proba(df.loc[te, cols])[:, 1]
        r = evaluate(y[te], s_te, amt[te], calibrate(y[va], s_va, BUDGET))
        r.update(n_features=len(cols), trees=int(m.best_iteration_), fit_seconds=round(time.time() - t0))
        res["steps"][name] = r
        preds[name] = (m, cols, s_va, s_te)
        log(f"{name}: {r}")
        OUT.write_text(json.dumps(res, indent=2))

    # Reason codes and top features for the aggregate model
    m, cols, s_va, s_te = preds["2. + Customer aggregates"]
    alerts = df.loc[te][s_te >= np.quantile(s_va, 1 - BUDGET)]
    codes = reason_codes(m, alerts[cols])
    res["reason_codes_v2"] = {k: int(v) for k, v in pd.Series([f for c in codes for f, _ in c]).value_counts().head(12).items()}
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    res["top_gain_features_v2"] = {k: round(float(v) / imp.sum(), 4) for k, v in imp.head(15).items()}
    res["engineered_feature_ranks_v2"] = {
        f: int(imp.index.get_loc(f)) + 1 for f in F.BEHAVIORAL + F.GRAPH + F.AGG if imp.index.get_loc(f) < 50
    }

    # 5. Cost-based tiers for the unweighted and amount-weighted aggregate models
    an_va, an_te = df.loc[va, "hybrid_score"].to_numpy(), df.loc[te, "hybrid_score"].to_numpy()
    res["tiers"] = {}
    for name in ["2. + Customer aggregates", "3. + Amount-weighted training"]:
        _, _, s_va, s_te = preds[name]
        top2 = s_te >= np.quantile(s_va, 1 - BUDGET)
        res["tiers"][name] = tiers(s_va, y[va], s_te, y[te], amt[te], top2)
        log(f"tiers {name}: {res['tiers'][name]['cost']}")
    OUT.write_text(json.dumps(res, indent=2))

    run_split_stream(res, df, tr, va, te, y, amt, preds["2. + Customer aggregates"])
    log("done")


if __name__ == "__main__":
    main()

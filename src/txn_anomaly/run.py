"""Stage 2: supervised models, evaluation, reason codes and the novel-fraud test.

Writes results/metrics.json and results/pr_curves.png. Computes stage 1 (anomaly scores)
in a subprocess first if they are not cached.

Usage: uv run python -m txn_anomaly.run [--hide C H R S] [--budget 0.02]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from . import features as F
from .common import SCORES, load_features, log, splits
from .models import fit_lgbm

OUT = Path("results")


def calibrate(y, s, budget):
    """Thresholds chosen on validation data only: best F1, and the top `budget` share of scores."""
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return {"f1": float(t[np.argmax(f1[:-1])]), "budget": float(np.quantile(s, 1 - budget))}


def evaluate(y, s, amt, thr):
    y = np.asarray(y).astype(bool)
    out = {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
    for name, t in thr.items():
        flag = s >= t
        tp = (flag & y).sum()
        prec, rec = tp / max(flag.sum(), 1), tp / max(y.sum(), 1)
        out[f"{name}_precision"] = prec
        out[f"{name}_recall"] = rec
        out[f"{name}_alert_rate"] = flag.mean()
        if name == "f1":
            out["f1"] = 2 * prec * rec / max(prec + rec, 1e-12)
        if name == "budget":
            out["budget_dollar_recall"] = amt[flag & y].sum() / amt[y].sum()
    return {k: round(float(v), 4) for k, v in out.items()}


def reason_codes(model, x, top=3):
    contrib = model.booster_.predict(x, pred_contrib=True)[:, :-1]  # SHAP values, minus bias column
    names = np.array(x.columns)
    order = np.argsort(-contrib, axis=1)[:, :top]
    return [[(names[j], round(float(contrib[i, j]), 3)) for j in row if contrib[i, j] > 0] for i, row in enumerate(order)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hide", nargs="*", default=list("CHRS"), help="products whose fraud is hidden in the novel-fraud test")
    ap.add_argument("--budget", type=float, default=0.02, help="share of transactions analysts can review")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    df = load_features()
    tr, va, te = splits(df)
    y, amt = df["isFraud"].to_numpy(), df["TransactionAmt"].to_numpy()
    res = {"split": {n: {"rows": int(m.sum()), "fraud_rate": round(float(y[m].mean()), 4),
                         "days": [int(df.day[m].min()), int(df.day[m].max())]} for n, m in [("train", tr), ("valid", va), ("test", te)]},
           "budget": args.budget}
    log(f"splits {res['split']}")

    if not SCORES.exists():
        subprocess.run([sys.executable, "-m", "txn_anomaly.anomaly"], check=True)
    scores = pd.read_parquet(SCORES)
    df = pd.concat([df, scores], axis=1)

    # 1. Unsupervised and semi-supervised detectors
    res["unsupervised"] = {}
    curves = {}
    for col, label in [("ae_score", "Autoencoder"), ("if_score", "Isolation Forest"), ("hybrid_score", "Autoencoder + Isolation Forest")]:
        thr = calibrate(y[va], df.loc[va, col].to_numpy(), args.budget)
        res["unsupervised"][label] = evaluate(y[te], df.loc[te, col].to_numpy(), amt[te], thr)
        curves[label] = df.loc[te, col].to_numpy()
        log(f"{label}: {res['unsupervised'][label]}")

    # 2. Supervised ablation: what each feature group adds
    base = F.base_columns(df.drop(columns=list(scores.columns)))
    sets = {
        "Base features": base,
        "+ Behavioral": base + F.BEHAVIORAL,
        "+ Behavioral + Graph": base + F.BEHAVIORAL + F.GRAPH,
        "+ Behavioral + Graph + Anomaly scores": base + F.BEHAVIORAL + F.GRAPH + ["ae_score", "if_score"],
    }
    res["supervised"], models = {}, {}
    for name, cols in sets.items():
        t0 = time.time()
        m = fit_lgbm(df.loc[tr, cols], y[tr], df.loc[va, cols], y[va])
        s_va, s_te = m.predict_proba(df.loc[va, cols])[:, 1], m.predict_proba(df.loc[te, cols])[:, 1]
        r = evaluate(y[te], s_te, amt[te], calibrate(y[va], s_va, args.budget))
        r.update(n_features=len(cols), trees=int(m.best_iteration_), fit_seconds=round(time.time() - t0))
        res["supervised"][name], models[name] = r, (m, cols, s_te)
        curves[f"LightGBM: {name}"] = s_te
        log(f"LightGBM {name}: {r}")
        (OUT / "metrics.json").write_text(json.dumps(res, indent=2))

    # 3. Reason codes for the alerts the final model would raise
    final = "+ Behavioral + Graph + Anomaly scores"
    m, cols, s_te = models[final]
    thr = np.quantile(m.predict_proba(df.loc[va, cols])[:, 1], 1 - args.budget)
    alerts = df.loc[te][s_te >= thr]
    codes = reason_codes(m, alerts[cols])
    counts = pd.Series([f for c in codes for f, _ in c]).value_counts()
    res["reason_codes"] = {
        "top_features_in_alert_reasons": {k: int(v) for k, v in counts.head(12).items()},
        "examples": [
            {"amount": round(float(a.TransactionAmt), 2), "product": str(a.ProductCD), "fraud": int(a.isFraud), "reasons": c}
            for (_, a), c in list(zip(alerts.iterrows(), codes))[:: max(1, len(codes) // 5)][:5]
        ],
    }
    imp = pd.Series(m.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
    res["top_gain_features"] = {k: round(float(v) / imp.sum(), 4) for k, v in imp.head(15).items()}

    # 4. Novel fraud: hide one product's fraud from training, see who still catches it
    res["novel_fraud"] = {}
    full = sets["+ Behavioral + Graph"]
    stack = sets[final]
    for p in args.hide:
        hidden = (df.ProductCD == p).to_numpy() & (y == 1)
        trp, vap = tr & ~hidden, va & ~hidden
        target = te & hidden
        seen = te & ~hidden & (y == 1)
        row = {"hidden_fraud_in_test": int(target.sum())}
        for name, cols in [("LightGBM (no anomaly scores)", full), ("LightGBM + anomaly scores", stack)]:
            mm = fit_lgbm(df.loc[trp, cols], y[trp], df.loc[vap, cols], y[vap], {"learning_rate": 0.1})
            t = np.quantile(mm.predict_proba(df.loc[vap, cols])[:, 1], 1 - args.budget)
            s = mm.predict_proba(df.loc[te, cols])[:, 1] >= t
            row[name] = {"hidden_recall": round(float(s[target[te]].mean()), 4), "seen_recall": round(float(s[seen[te]].mean()), 4)}
        for col, name in [("ae_score", "Autoencoder"), ("hybrid_score", "Autoencoder + Isolation Forest")]:
            t = np.quantile(df.loc[vap, col], 1 - args.budget)
            s = df.loc[te, col].to_numpy() >= t
            row[name] = {"hidden_recall": round(float(s[target[te]].mean()), 4), "seen_recall": round(float(s[seen[te]].mean()), 4)}
        res["novel_fraud"][p] = row
        log(f"novel fraud, hidden product {p}: {row}")
        (OUT / "metrics.json").write_text(json.dumps(res, indent=2))

    # Plots and outputs
    fig, ax = plt.subplots(figsize=(7, 5))
    for label, s in curves.items():
        p_, r_, _ = precision_recall_curve(y[te], s)
        ax.plot(r_, p_, label=f"{label} (AP {average_precision_score(y[te], s):.3f})", lw=1.4)
    ax.set(xlabel="Recall", ylabel="Precision", title="Test period precision and recall (last 32 days)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "pr_curves.png", dpi=150)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    log("done")


if __name__ == "__main__":
    main()

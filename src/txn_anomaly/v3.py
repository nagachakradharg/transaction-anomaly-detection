"""Version 3: three upgrades over v2 step 1 (the best v2 model, LightGBM on 467 features).

1. Feature pruning: keep the top 150 features by LightGBM gain and retrain (faster to train
   and to score).
2. CatBoost on the pruned features, with card, address and email fields as native categoricals,
   blended with LightGBM.
3. ECOD (PyOD) as an anomaly detector next to the Isolation Forest, in place of the autoencoder.

Each model runs in its own process (OpenMP runtimes clash on macOS) and caches its validation
and test scores in data/cache. Writes results/metrics_v3.json.

Usage: uv run python -m txn_anomaly.v3 [--stage lgb|cat|ecod|bench|combine]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from .common import load_features, log, percentile_of, scores_path, splits

TRAIN_END = 135
N_KEEP = 150
SEED = 7
CACHE = Path("data/cache")
PRUNED = CACHE / "v3_pruned_features.json"
OUT = Path("results/metrics_v3.json")
# Numeric ID fields that CatBoost also gets as categories (target statistics per value)
CAT_COPIES = ["card1", "card2", "card5", "addr1"]


def _frame():
    df = load_features()
    _, _, te = splits(df)
    tr, va, _ = splits(df, TRAIN_END)
    cols = F.base_columns(df) + F.BEHAVIORAL + F.GRAPH
    return df, tr, va, te, cols


def _save(name, df, va, te, scores_va, scores_te, info):
    out = pd.DataFrame(index=df.index[va | te])
    for k in scores_va:
        s = pd.Series(np.nan, index=df.index)
        s[va], s[te] = scores_va[k], scores_te[k]
        out[k] = s[va | te].to_numpy()
    out.to_parquet(CACHE / f"v3_{name}.parquet")
    (CACHE / f"v3_{name}.json").write_text(json.dumps(info, indent=2))


def _predict_timed(predict, x):
    t0 = time.perf_counter()
    s = predict(x)
    return s, round((time.perf_counter() - t0) / len(x) * 1e6, 1)  # microseconds per transaction


def stage_lgb():
    from .models import fit_lgbm

    df, tr, va, te, cols = _frame()
    y = df["isFraud"].to_numpy()
    sva, ste, info = {}, {}, {}
    for name in ["lgb_full", "lgb_pruned"]:
        c = cols if name == "lgb_full" else json.loads(PRUNED.read_text())
        t0 = time.time()
        m = fit_lgbm(df.loc[tr, c], y[tr], df.loc[va, c], y[va])
        fit = round(time.time() - t0)
        sva[name] = m.predict_proba(df.loc[va, c])[:, 1]
        ste[name], us = _predict_timed(lambda x: m.predict_proba(x)[:, 1], df.loc[te, c])
        info[name] = {"n_features": len(c), "trees": int(m.best_iteration_), "fit_seconds": fit, "predict_us_per_txn": us}
        if name == "lgb_full":
            imp = pd.Series(m.booster_.feature_importance("gain"), index=c).sort_values(ascending=False)
            PRUNED.write_text(json.dumps(list(imp.index[:N_KEEP])))
            info[name]["gain_share_of_top_150"] = round(float(imp.iloc[:N_KEEP].sum() / imp.sum()), 4)
            info[name]["engineered_in_top_150"] = [f for f in imp.index[:N_KEEP] if f in F.BEHAVIORAL + F.GRAPH]
        log(f"{name}: {info[name]}")
    _save("lgb", df, va, te, sva, ste, info)


def stage_cat():
    from catboost import CatBoostClassifier, Pool

    df, tr, va, te, _ = _frame()
    y = df["isFraud"].to_numpy()
    cols = json.loads(PRUNED.read_text())
    x = df[cols].copy()
    def as_cat(s):  # CatBoost needs plain strings, with missing values as their own category
        s = s.astype(object)
        return s.where(s.notna(), "missing").map(str)

    cats = [c for c in cols if isinstance(x[c].dtype, pd.CategoricalDtype)]
    for c in cats:
        x[c] = as_cat(x[c])
    for c in CAT_COPIES:
        x[f"{c}_cat"] = as_cat(df[c].astype("Int64"))
        cats.append(f"{c}_cat")
    if "P_emaildomain" not in cats:
        x["P_emaildomain"] = as_cat(df["P_emaildomain"])
        cats.append("P_emaildomain")
    log(f"catboost: {x.shape[1]} features, {len(cats)} categorical")
    m = CatBoostClassifier(
        iterations=3000, learning_rate=0.08, depth=8, eval_metric="PRAUC", od_type="Iter", od_wait=200,
        use_best_model=True, border_count=128, random_seed=SEED, thread_count=-1, verbose=250,
    )
    t0 = time.time()
    m.fit(Pool(x[tr], y[tr], cat_features=cats), eval_set=Pool(x[va], y[va], cat_features=cats))
    fit = round(time.time() - t0)
    s_va = m.predict_proba(Pool(x[va], cat_features=cats))[:, 1]
    s_te, us = _predict_timed(lambda z: m.predict_proba(Pool(z, cat_features=cats))[:, 1], x[te])
    info = {"catboost": {"n_features": x.shape[1], "n_categorical": len(cats), "trees": int(m.get_best_iteration()) + 1,
                         "fit_seconds": fit, "predict_us_per_txn": us}}
    log(f"catboost: {info}")
    _save("cat", df, va, te, {"catboost": s_va}, {"catboost": s_te}, info)


def stage_ecod():
    from pyod.models.ecod import ECOD

    df, tr, va, te, _ = _frame()
    x = df[F.UNSUP_NUMERIC].astype(np.float64)
    x = x.fillna(x[tr].median()).to_numpy()
    t0 = time.time()
    det = ECOD().fit(x[tr])  # unsupervised: labels never used
    fit = round(time.time() - t0)
    s = np.full(len(df), np.nan)
    s[tr] = det.decision_scores_
    # Score one day at a time against the training distribution, so a day's score never
    # depends on later transactions
    day = df["day"].to_numpy()
    t0 = time.time()
    for d in np.unique(day[~tr]):
        rows = ~tr & (day == d)
        s[rows] = det.decision_function(x[rows])
    us = round((time.time() - t0) / (~tr).sum() * 1e6, 1)
    pd.DataFrame({"ecod_score": s}, index=df.index).to_parquet(CACHE / "v3_ecod.parquet")
    info = {"ecod": {"n_features": x.shape[1], "fit_seconds": fit, "score_us_per_txn": us}}
    (CACHE / "v3_ecod.json").write_text(json.dumps(info, indent=2))
    log(f"ecod: {info}")


def stage_bench():
    """Fair speed test: the same 300 trees for full and pruned feature sets, back to back,
    timed twice each in alternating order. Fit times inside stage_lgb vary with early stopping
    and machine load, so they are not a clean comparison."""
    from .models import fit_lgbm

    df, tr, va, te, cols = _frame()
    y = df["isFraud"].to_numpy()
    sets = {"lgb_full": cols, "lgb_pruned": json.loads(PRUNED.read_text())}
    out = {k: {"fit_seconds_300_trees": [], "predict_us_per_txn_300_trees": []} for k in sets}
    for _ in range(2):
        for name, c in sets.items():
            t0 = time.perf_counter()
            m = fit_lgbm(df.loc[tr, c], y[tr], df.loc[va, c], y[va], {"n_estimators": 300})
            out[name]["fit_seconds_300_trees"].append(round(time.perf_counter() - t0, 1))
            out[name]["predict_us_per_txn_300_trees"].append(_predict_timed(lambda x: m.predict_proba(x)[:, 1], df.loc[te, c])[1])
            log(f"bench {name}: {out[name]}")
    out = {k: {m: min(v) for m, v in d.items()} for k, d in out.items()}  # best of two runs
    (CACHE / "v3_bench.json").write_text(json.dumps(out, indent=2))
    log(f"bench: {out}")


def _z_logit(s, ref):
    """Standardized log-odds, with mean and spread from validation scores of the same model."""
    lo = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    r = lo(ref)
    return (lo(s) - r.mean()) / r.std()


def stage_combine():
    from sklearn.metrics import average_precision_score, roc_auc_score

    from .improve import BUDGET, daily_top, flag_stats, stream_flags, tiers
    from .run import calibrate, evaluate

    df, tr, va, te, _ = _frame()
    y, amt, day = df["isFraud"].to_numpy(), df["TransactionAmt"].to_numpy(np.float64), df["day"].to_numpy()
    preds = pd.concat([pd.read_parquet(CACHE / "v3_lgb.parquet"), pd.read_parquet(CACHE / "v3_cat.parquet")], axis=1)
    info = {**json.loads((CACHE / "v3_lgb.json").read_text()), **json.loads((CACHE / "v3_cat.json").read_text())}
    pva, pte = preds.loc[df.index[va]], preds.loc[df.index[te]]
    res = {"train_end_day": TRAIN_END, "budget": BUDGET, "n_keep": N_KEEP, "models": {}, "blends": {}}
    if (CACHE / "v3_bench.json").exists():
        res["speed_benchmark"] = json.loads((CACHE / "v3_bench.json").read_text())

    def score(name, s_va, s_te, extra=None):
        r = evaluate(y[te], s_te, amt[te], calibrate(y[va], s_va, BUDGET))
        r.update(extra or {})
        log(f"{name}: {r}")
        return r

    for name in ["lgb_full", "lgb_pruned", "catboost"]:
        res["models"][name] = score(name, pva[name].to_numpy(), pte[name].to_numpy(), info[name])

    # Blends of standardized log-odds. The LightGBM weight is picked on validation PR-AUC.
    blend_scores = {}
    for lgb in ["lgb_full", "lgb_pruned"]:
        zva = {k: _z_logit(pva[k].to_numpy(), pva[k].to_numpy()) for k in [lgb, "catboost"]}
        zte = {k: _z_logit(pte[k].to_numpy(), pva[k].to_numpy()) for k in [lgb, "catboost"]}
        grid = np.round(np.arange(0, 1.01, 0.1), 1)
        ap_va = [average_precision_score(y[va], w * zva[lgb] + (1 - w) * zva["catboost"]) for w in grid]
        for w, tag in [(0.5, "equal weights"), (float(grid[int(np.argmax(ap_va))]), "weight from validation")]:
            s_va, s_te = w * zva[lgb] + (1 - w) * zva["catboost"], w * zte[lgb] + (1 - w) * zte["catboost"]
            name = f"{lgb} + catboost, {tag}"
            res["blends"][name] = score(name, s_va, s_te, {"lgb_weight": w})
            blend_scores[name] = (s_va, s_te)

    # Cost-based tiers: v2 step 1 model (reproduced here as lgb_full) vs the best blend on validation
    best = max(res["blends"], key=lambda k: average_precision_score(y[va], blend_scores[k][0]))
    res["best_blend"] = best
    res["tiers"] = {}
    for name, (s_va, s_te) in {"lgb_full": (pva["lgb_full"].to_numpy(), pte["lgb_full"].to_numpy()), best: blend_scores[best]}.items():
        res["tiers"][name] = tiers(s_va, y[va], s_te, y[te], amt[te], s_te >= np.quantile(s_va, 1 - BUDGET))
        log(f"tiers {name}: {res['tiers'][name]['cost']}")

    # Anomaly detectors on test: ranking quality and a fair daily top-2% queue
    an = pd.concat([pd.read_parquet(scores_path(TRAIN_END)), pd.read_parquet(CACHE / "v3_ecod.parquet")], axis=1)
    an["if_ecod_score"] = (percentile_of(an.loc[tr, "if_score"], an["if_score"]) + percentile_of(an.loc[tr, "ecod_score"], an["ecod_score"])) / 2
    res["ecod"] = json.loads((CACHE / "v3_ecod.json").read_text())["ecod"]
    labels = {"ae_score": "Autoencoder", "if_score": "Isolation Forest", "hybrid_score": "Autoencoder + IF (v2)",
              "ecod_score": "ECOD", "if_ecod_score": "IF + ECOD"}
    res["anomaly"] = {}
    for col, label in labels.items():
        s = an.loc[te, col].to_numpy()
        flag = daily_top(s, day[te], BUDGET)
        row = {"pr_auc": round(float(average_precision_score(y[te], s)), 4), "roc_auc": round(float(roc_auc_score(y[te], s)), 4),
               "daily_top_2pct": flag_stats(flag, y[te], amt[te])}
        for p in "CHRS":
            hidden = ((df.ProductCD == p).to_numpy() & (y == 1))[te]
            row[f"hidden_recall_{p}"] = round(float(flag[hidden].mean()), 4)
        res["anomaly"][label] = row
        log(f"anomaly {label}: {row}")

    # Split stream with the best blend: most of the 2% budget to the blend, 0.25% to IF + ECOD
    s_va, s_te = blend_scores[best]
    res["split_stream"] = {}
    for col in ["hybrid_score", "if_ecod_score"]:
        for share in [0.0, 0.0025]:
            key = "blend only" if share == 0 else f"blend + {labels[col]} at {share:.2%}"
            res["split_stream"][key] = flag_stats(stream_flags(s_va, s_te, an.loc[te, col].to_numpy(), day[te], share), y[te], amt[te])
    log(f"split stream: {res['split_stream']}")
    OUT.write_text(json.dumps(res, indent=2))
    log(f"wrote {OUT}")


STAGES = {"lgb": stage_lgb, "cat": stage_cat, "ecod": stage_ecod, "bench": stage_bench, "combine": stage_combine}


def main():
    if "--stage" in sys.argv:
        STAGES[sys.argv[sys.argv.index("--stage") + 1]]()
        return
    for stage, done in [("lgb", "v3_lgb.parquet"), ("cat", "v3_cat.parquet"), ("ecod", "v3_ecod.parquet"), ("bench", "v3_bench.json"), ("combine", None)]:
        if done and (CACHE / done).exists():
            log(f"stage {stage}: cached")
            continue
        log(f"stage {stage}")
        subprocess.run([sys.executable, "-m", "txn_anomaly.v3", "--stage", stage], check=True)


if __name__ == "__main__":
    main()

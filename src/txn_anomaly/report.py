"""Render results/metrics.json as markdown tables (results/summary.md)."""
import json
from pathlib import Path


def pct(x):
    return f"{100 * x:.1f}%"


def main():
    r = json.loads(Path("results/metrics.json").read_text())
    b = pct(r["budget"])
    lines = [f"# Results\n\nTest period: days {r['split']['test']['days'][0]} to {r['split']['test']['days'][1]}, "
             f"{r['split']['test']['rows']:,} transactions, {pct(r['split']['test']['fraud_rate'])} fraud. "
             f"Review budget: top {b} of transactions, threshold set on the validation period.\n"]

    def table(title, rows):
        lines.append(f"\n## {title}\n")
        lines.append(f"| Model | Features | PR-AUC | ROC-AUC | Actual alert rate | Precision | Recall | Dollar recall | Best F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, m in rows.items():
            lines.append(f"| {name} | {m.get('n_features', '')} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {pct(m['budget_alert_rate'])} | "
                         f"{pct(m['budget_precision'])} | {pct(m['budget_recall'])} | {pct(m['budget_dollar_recall'])} | {m['f1']:.3f} |")

    table("Supervised LightGBM, feature ablation", {f"LightGBM: {k}": v for k, v in r["supervised"].items()})
    table("Unsupervised and semi-supervised detectors", r["unsupervised"])
    lines.append("\nNote: these thresholds were set on validation, and the anomaly scores drift, so they flagged about 3.5% of "
                 "test traffic instead of 2%. The version 2 split-stream table compares them at a true 2% daily budget.")
    if "interpretable" in r:
        table("Interpretable model: named fields only (no anonymized Vesta columns)", r["interpretable"])

    lines.append(f"\n## Novel fraud (version 1, superseded): recall on a product's fraud hidden from training\n")
    lines.append("Superseded: the anomaly detectors here flagged about 3.5% of test traffic against LightGBM's 2%, "
                 "which flatters them. See the version 2 split-stream table for the like-for-like comparison.\n")
    models = ["LightGBM (no anomaly scores)", "LightGBM + anomaly scores", "Autoencoder", "Autoencoder + Isolation Forest"]
    lines.append("| Hidden product | Hidden frauds in test | " + " | ".join(models) + " |")
    lines.append("|---|---:|" + "---:|" * len(models))
    for p, row in r["novel_fraud"].items():
        lines.append(f"| {p} | {row['hidden_fraud_in_test']} | " + " | ".join(pct(row[m]["hidden_recall"]) for m in models) + " |")

    lines.append("\n## Most common reasons in the final model's alerts (top SHAP contributors)\n")
    lines.append("| Feature | Alerts where it is a top-3 reason |\n|---|---:|")
    for f, n in r["reason_codes"]["top_features_in_alert_reasons"].items():
        lines.append(f"| `{f}` | {n} |")
    v2 = Path("results/metrics_v2.json")
    if v2.exists():
        lines += render_v2(json.loads(v2.read_text()))
    v3 = Path("results/metrics_v3.json")
    if v3.exists():
        lines += render_v3(json.loads(v3.read_text()))
    Path("results/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def render_v2(r):
    b = pct(r["budget"])
    L = [f"\n# Version 2: improvements (train to day {r['train_end_day']}, same test period)\n",
         f"| Step | PR-AUC | ROC-AUC | Precision @ {b} | Recall @ {b} | Dollar recall @ {b} | Best F1 |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    rows = {"Baseline (v1 best)": r["baseline_v1"], **r["steps"]}
    for name, m in rows.items():
        L.append(f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {pct(m['budget_precision'])} | {pct(m['budget_recall'])} | "
                 f"{pct(m['budget_dollar_recall'])} | {m['f1']:.3f} |")
    if "tiers" in r:
        for name, t in r["tiers"].items():
            a = t["assumptions"]
            L.append(f"\n## Cost-based tiers: {name}\n")
            L.append(f"Assumptions (illustrative): ${a['review_cost']:.0f} per review, ${a['false_decline_cost']:.0f} per wrongly blocked "
                     f"customer, block when validation precision is at least {pct(a['block_precision_target'])}, reviewers catch "
                     "every fraud they see. Review when calibrated fraud probability x amount exceeds the review cost.\n")
            L.append("| Tier | Share of transactions | Precision | Fraud dollars |\n|---|---:|---:|---:|")
            for tier, v in t["tiers"].items():
                prec = pct(v["precision"]) if v.get("precision") is not None else ""
                L.append(f"| {tier} | {pct(v['share'])} | {prec} | ${v['fraud_dollars']:,.0f} |")
            L.append("\n| Policy | Fraud dollars lost | Reviews | False declines | Total cost |\n|---|---:|---:|---:|---:|")
            for pol, c in t["cost"].items():
                L.append(f"| {pol.replace('_', ' ')} | ${c['fraud_dollars_lost']:,.0f} | {c['reviews']:,} | {c['false_declines']:,} | ${c['total_cost']:,.0f} |")
    if "split_stream" in r:
        ss = r["split_stream"]
        L.append(f"\n## Split alert stream: LightGBM plus a slice of the {b} budget for anomaly scores\n")
        L.append("The anomaly slice is the top share of each day's transactions that LightGBM did not flag, so every row uses the same budget.\n")
        L.append("| Anomaly share | Alert rate | Precision | Recall | Dollar recall |\n|---|---:|---:|---:|---:|")
        for k, v in ss["all_fraud"].items():
            L.append(f"| {k.replace('anomaly share ', '').replace('0.00%', 'none (LightGBM only)')} | {pct(v['alert_rate'])} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['dollar_recall'])} |")
        if ss.get("hidden_fraud"):
            shares = [k for k in next(iter(ss["hidden_fraud"].values())) if k.startswith("anomaly")]
            shares = [k for k in shares if "only" not in k] + [k for k in shares if "only" in k]
            L.append("\nRecall on fraud hidden from training, by anomaly share:\n")
            L.append("| Hidden product | Hidden frauds | " + " | ".join(k.replace("anomaly share ", "share ").replace("share 0.00%", "LightGBM only") for k in shares)
                     + " |")
            L.append("|---|---:|" + "---:|" * len(shares))
            for p, row in ss["hidden_fraud"].items():
                L.append(f"| {p} | {row['hidden_fraud_in_test']} | " + " | ".join(pct(row[k]["hidden_recall"]) for k in shares) + " |")
    if "engineered_feature_ranks_v2" in r:
        L.append("\n## Engineered features in the top 50 by gain (v2 model)\n")
        L.append("| Feature | Rank |\n|---|---:|")
        for f, k in sorted(r["engineered_feature_ranks_v2"].items(), key=lambda x: x[1]):
            L.append(f"| `{f}` | {k} |")
    return L


def render_v3(r):
    b = pct(r["budget"])
    L = [f"\n# Version 3: feature pruning, CatBoost blend, ECOD (train to day {r['train_end_day']}, same test period)\n",
         f"| Model | Features | PR-AUC | ROC-AUC | Precision @ {b} | Recall @ {b} | Dollar recall @ {b} | Best F1 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    blends = {k: v for k, v in r["blends"].items() if not (k.endswith("weight from validation") and v["lgb_weight"] == 0.5)}
    for name, m in {**r["models"], **blends}.items():
        L.append(f"| {name} | {m.get('n_features', '')} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | {pct(m['budget_precision'])} | "
                 f"{pct(m['budget_recall'])} | {pct(m['budget_dollar_recall'])} | {m['f1']:.3f} |")
    L.append(f"\nBlends average each model's log-odds, standardized on validation. A weight search on validation also picked equal weights. "
             f"Best blend on validation: {r['best_blend']}.")
    if "speed_benchmark" in r:
        L.append("\n## Speed: full vs pruned LightGBM (same 300 trees, back to back, best of two runs)\n")
        L.append("| Feature set | Features | Fit (s) | Scoring (µs per transaction) |\n|---|---:|---:|---:|")
        for name, v in r["speed_benchmark"].items():
            L.append(f"| {name} | {r['models'][name]['n_features']} | {v['fit_seconds_300_trees']} | {v['predict_us_per_txn_300_trees']} |")
        L.append("\nWall-clock fit times from the main runs are not reported: the laptop was on battery and slept during them.")
    L.append("\n## Cost-based tiers, v3\n")
    L.append("| Model | Block share | Block precision | Review share | Fraud $ lost | Reviews | False declines | Total cost |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, t in r["tiers"].items():
        c, tr = t["cost"]["cost_based_tiers"], t["tiers"]
        L.append(f"| {name} | {pct(tr['block']['share'])} | {pct(tr['block']['precision'] or 0)} | {pct(tr['review']['share'])} | "
                 f"${c['fraud_dollars_lost']:,.0f} | {c['reviews']:,} | {c['false_declines']:,} | ${c['total_cost']:,.0f} |")
    L.append(f"\n## Anomaly detectors, v3 (daily top {b} queue)\n")
    L.append("| Detector | PR-AUC | ROC-AUC | Precision | Recall | Hidden C | Hidden H | Hidden R | Hidden S |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, a in r["anomaly"].items():
        d = a["daily_top_2pct"]
        L.append(f"| {name} | {a['pr_auc']:.3f} | {a['roc_auc']:.3f} | {pct(d['precision'])} | {pct(d['recall'])} | "
                 + " | ".join(pct(a[f"hidden_recall_{p}"]) for p in "CHRS") + " |")
    L.append("\nHidden recall here is the share of each product's test fraud in the queue. The detectors never use labels, "
             "so no retraining is needed per product.")
    L.append(f"\n## Split stream with the best blend\n")
    L.append("| Stream | Alert rate | Precision | Recall | Dollar recall |\n|---|---:|---:|---:|---:|")
    for k, v in r["split_stream"].items():
        L.append(f"| {k} | {pct(v['alert_rate'])} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['dollar_recall'])} |")
    return L


if __name__ == "__main__":
    main()

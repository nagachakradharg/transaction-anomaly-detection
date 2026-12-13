# Transaction Fraud and Anomaly Detection

Fraud detection on **590,540 real card-not-present transactions** from the IEEE-CIS (Vesta) dataset, built the way a bank would have to run it:
- time-ordered splits
- a fixed analyst review budget
- leakage tests
- reason codes for every alert
- a cost-based decision policy
- a stress test for fraud patterns the model has never seen

![Precision and recall on the test period](results/pr_curves.png)

*Precision and recall curves from version 1 (trained through day 120). Version 2 and 3 numbers are in the tables below.*

## Key results

Test period: the last 32 days (92,427 transactions, 3.5% fraud, $487K of fraud). Every threshold was set on earlier data and never tuned on test.

| | Result |
|---|---|
| Final model | LightGBM (467 features) blended with CatBoost (154 features), trained through day 135: **PR-AUC 0.644, ROC-AUC 0.931**, up from 0.619 and 0.923 for LightGBM alone |
| At a 2% review budget | **80% precision, 49% of fraud caught** (a 2% budget can catch at most about 57%), 37% of fraud dollars caught |
| Cost-based tiers | Auto-block 1.6% of traffic at 89% precision. Review when expected loss beats the review cost. **Total cost $150K vs $326K for "review the top 2%" and $487K with no model**, under the assumptions below |
| Feature pruning | The top 150 of 467 features keep 99% of the PR-AUC (0.614 vs 0.619), train 15% faster and score 20% faster |
| Novel fraud | With one product's fraud hidden from training, the anomaly detectors caught **9% of a pattern LightGBM missed entirely**, and 28% vs 22% on another. They did worse on the other two |
| Engineered features | 30-day volume per billing region and email domain rank 5th and 6th of 504 features by gain. Customers sharing a card group in 30 days ranks 15th |

Full tables are in [results/summary.md](results/summary.md). Raw numbers are in [results/metrics.json](results/metrics.json) (version 1), [results/metrics_v2.json](results/metrics_v2.json) (version 2) and [results/metrics_v3.json](results/metrics_v3.json) (version 3).

## What I built

**Leakage-safe features** ([features.py](src/txn_anomaly/features.py)). Each feature uses only the current and earlier transactions, and tests prove it.

- **Behavioral.** Vesta has no customer id, so I rebuild one from card, billing address and account start date (`day - D1`). That gives 217,850 proxy customers. Features:
  - transaction counts and amount sums over 1 hour, 24 hours and 7 days
  - spending z-score against the customer's own history
  - time since the previous transaction
  - first use of a new product, email domain or device
- **Graph.** 30-day degrees in bipartite graphs linking customers, device fingerprints (device, OS, browser, screen), card groups and email domains. A fraud ring shows up as one device serving many customers, or one customer hopping across devices.
- **Customer aggregates.** Each customer's past average of 17 Vesta columns, and how far the current transaction sits from it. Plus 30-day volume per card group, billing region and email domain.

**Models.**
- **LightGBM** (supervised), with early stopping on validation PR-AUC.
- **CatBoost** (supervised) on the top 150 LightGBM features, with card, billing region and email domain as native categoricals. Blended with LightGBM by averaging standardized log-odds.
- **Autoencoder** (PyTorch). Semi-supervised: trained on known-good transactions only, scored by reconstruction error.
- **Isolation Forest** (unsupervised).
- **ECOD** (unsupervised, PyOD): flags values in the tails of each feature's distribution. No parameters to tune.
- **Hybrid score:** the two anomaly scores combined as percentiles. Anomaly scores on training rows are cross-fitted by customer, so no row is scored by a model that saw it.

**Decision layer.**
- **Review budget:** alert on the top 2% of transactions.
- **Cost-based tiers:**
  - Auto-block above the score where validation precision reaches 90%.
  - Send to review when calibrated fraud probability × amount exceeds the cost of a review (isotonic calibration on validation).
  - Approve the rest.
- **Reason codes:** per-alert SHAP contributions (LightGBM `pred_contrib`).

**Evaluation.**
- **Time-based split:**
  - Version 1: train on days 1 to 120, validate on 121 to 150.
  - Version 2: train through day 135, validate on 136 to 150.
  - Both test on days 151 to 182.
- **Metrics:** PR-AUC, plus precision, recall and dollar recall at the budget. ROC-AUC is reported but flatters rare-event models.
- **Novel-fraud stress test:** drop one product's fraud from training and validation, then measure how much of it each approach still catches.

## Version 2: what moved the numbers, and what did not

| Change | PR-AUC | Recall @ 2% | Verdict |
|---|---:|---:|---|
| Version 1 baseline | 0.587 | 44.7% | |
| 1. Train on more recent data (through day 135) | **0.619** | **47.4%** | Helped. Fraud drifts, so recency matters most |
| 2. + Customer aggregates | 0.613 | 46.8% | No gain |
| 3. + Amount-weighted training (frauds weighted by √amount) | 0.609 | 46.6% | No gain in dollar recall |
| 4. Give 0.25% to 0.5% of the budget to anomaly scores | | 43.8% to 39.1% | Cost more known fraud than it found new fraud |
| 5. Cost-based tiers instead of a flat 2% | | | **Halved total cost** in the cost model |

**Why the aggregates didn't help.** The winning Kaggle solutions computed each customer's statistics over all of their transactions, future ones included, across the train and test files. Restricted to past transactions only, as a live system would be, the same idea adds nothing beyond Vesta's own columns. The aggregates rank high by gain, but they replace information the model already had.

**Cost-based tiers in detail.** These come from the aggregates model; the tier logic doesn't depend on which model scores the transactions.

| Policy | Fraud $ lost | Reviews | Good customers blocked | Total cost |
|---|---:|---:|---:|---:|
| No model | $487,462 | 0 | 0 | $487,462 |
| Review the top 2% | $309,541 | 1,941 | 0 | $328,951 |
| **Cost-based tiers** | **$105,281** | 5,674 | 149 | **$165,746** |

The assumptions are illustrative and set in [improve.py](src/txn_anomaly/improve.py):
- $10 per review
- $25 per wrongly blocked customer
- reviewers catch every fraud they see

The tiers need about 3 times the review volume, about 6% of traffic, and spend it where the dollars are. A real deployment would set these costs with the fraud operations team.

**Anomaly detectors at a fair, equal budget** (top 2% of each day's traffic):

| Hidden product | Frauds hidden | LightGBM | Anomaly detectors |
|---|---:|---:|---:|
| C | 1,320 | 0.0% | **9.4%** |
| H | 170 | 7.6% | 6.5% |
| R | 221 | **30.3%** | 14.0% |
| S | 165 | 21.8% | **28.5%** |

On all fraud, the anomaly detectors alone reach 11.6% precision against LightGBM's 77%. They catch some fraud the supervised model has never seen, but not enough to justify taking budget from it on this dataset. A better use is a separate low-volume queue to watch for new patterns.

## Version 3: a second model, fewer features, a better anomaly score

[v3.py](src/txn_anomaly/v3.py) runs each model in its own process and caches its scores.

| Change | PR-AUC | Precision @ 2% | Recall @ 2% | Verdict |
|---|---:|---:|---:|---|
| LightGBM, 467 features (v2 best) | 0.619 | 77.9% | 47.4% | |
| LightGBM, top 150 features by gain | 0.614 | 78.0% | 47.1% | Same accuracy, simpler and faster |
| CatBoost, 154 features | 0.605 | 74.8% | 47.1% | Weaker alone |
| **LightGBM + CatBoost blend** | **0.644** | **80.2%** | **48.5%** | **Best model**. The two make different mistakes |
| Pruned LightGBM + CatBoost blend | 0.640 | 80.3% | 48.0% | Nearly as good on a third of the LightGBM features |

The blend also lowers the cost-based tiers' total from $162K (LightGBM alone) to **$150K**, mostly by blocking more fraud at the same precision.

**Speed of pruning**, measured with the same 300 trees run back to back: fit 41 s vs 49 s, scoring 7.3 vs 9.2 µs per transaction. Tree models score in time set by the number of trees, not features, so the bigger win is operational: a third as many features to compute, monitor and explain in production.

**Anomaly detectors**, each given the top 2% of each day's traffic:

| Detector | Precision | Recall | Hidden C | Hidden H | Hidden R | Hidden S |
|---|---:|---:|---:|---:|---:|---:|
| Autoencoder + Isolation Forest (v2) | 11.6% | 6.7% | 9.4% | 6.5% | 14.0% | 28.5% |
| Isolation Forest alone | 17.4% | 10.1% | 14.9% | 7.6% | 14.0% | **49.7%** |
| ECOD alone | 16.7% | 9.6% | 21.7% | 0.0% | 9.0% | 0.0% |
| **Isolation Forest + ECOD** | **20.0%** | **11.6%** | **24.4%** | 1.8% | 12.2% | 11.5% |

Hidden columns are the share of each product's test fraud that lands in the queue. Swapping the autoencoder for ECOD almost doubles the queue's precision and finds 24% of product C fraud, which LightGBM trained without C catches none of. But each detector misses different products, and I picked between them on the test period, so treat this as a direction, not a tuned result. Taking 0.25% of the budget from the blend for anomaly alerts still costs more known fraud (recall 48.5% to 43.7%) than it finds new fraud.

## A measurement bug I caught

In version 1, the anomaly detectors' thresholds were set on the validation month. Their scores drifted, so on test they flagged about **3.5% of traffic instead of 2%**. That made them look better than LightGBM on unseen fraud: 10% vs 0% on product C, at a budget 75% larger.

Version 2 fixes this with a daily queue: each day, the top 2% of that day's transactions. The comparison above is like-for-like. The v1 tables are kept in [results/summary.md](results/summary.md) and marked superseded.

## Leakage safeguards

[tests/test_features.py](tests/test_features.py) checks four things:
- Removing future transactions leaves every past feature unchanged.
- Flipping all fraud labels changes no feature.
- Window counts match a brute-force recount.
- Customer averages match a brute-force recount.

Two further safeguards: anomaly scores are cross-fitted, and thresholds and calibration come from validation only.

## Run it

The data is the Kaggle [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) competition's `train_transaction.csv` and `train_identity.csv`. Only the train files have labels, so all splits come from them. The data is not redistributed here.

```bash
uv sync
ln -s /path/to/ieee-fraud-detection data/raw
uv run pytest
uv run python -m txn_anomaly.run          # version 1 baseline, about 75 min on an M1 Pro
uv run python -m txn_anomaly.compact      # interpretable-model experiment, about 5 min
uv run python -m txn_anomaly.improve      # version 2, about 60 min
uv run python -m txn_anomaly.v3           # version 3, about 1 to 2 hours plugged in (CatBoost is the slow part)
uv run python -m txn_anomaly.report       # results/summary.md
```

Anomaly scores are computed in a subprocess ([anomaly.py](src/txn_anomaly/anomaly.py)). PyTorch and LightGBM each ship their own OpenMP runtime, and loading both in one process segfaults on macOS.

## Other findings

- **Unsupervised alone is weak here.** Isolation Forest reaches PR-AUC 0.098, ECOD 0.066 and the autoencoder 0.047, against a base rate of 0.035. Most fraud in this data does not look like an outlier.
- **Explainability has a price.** Alerts are driven mostly by anonymized columns (`C13`, `C1`, `V258`). A model on 38 readable features (named raw fields plus my behavioral and graph features) reaches PR-AUC 0.26, less than half the full model.

## Limitations

- **Labels:** Vesta labels every later transaction of a reported account as fraud, so per-customer features partly track that labeling rule.
- **Proxy customer id:** it is a heuristic and will merge or split some real customers.
- **No customer-level split:** splits are by time only. A customer seen in training can reappear in test, as happens in production.
- **Single run:** one seed and one test window. Differences of about 0.01 PR-AUC are within the noise I would expect.
- **Cost model:** it uses illustrative costs and assumes perfect reviewers.

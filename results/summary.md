# Results

Test period: days 151 to 182, 92,427 transactions, 3.5% fraud. Review budget: top 2.0% of transactions, threshold set on the validation period.


## Supervised LightGBM, feature ablation

| Model | Features | PR-AUC | ROC-AUC | Actual alert rate | Precision | Recall | Dollar recall | Best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM: Base features | 448 | 0.580 | 0.907 | 2.0% | 74.1% | 43.2% | 33.3% | 0.562 |
| LightGBM: + Behavioral | 462 | 0.579 | 0.905 | 2.1% | 74.4% | 43.9% | 34.9% | 0.559 |
| LightGBM: + Behavioral + Graph | 467 | 0.587 | 0.911 | 2.1% | 74.4% | 44.7% | 37.3% | 0.570 |
| LightGBM: + Behavioral + Graph + Anomaly scores | 469 | 0.583 | 0.912 | 2.1% | 72.3% | 44.6% | 35.4% | 0.557 |

## Unsupervised and semi-supervised detectors

| Model | Features | PR-AUC | ROC-AUC | Actual alert rate | Precision | Recall | Dollar recall | Best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Autoencoder |  | 0.045 | 0.606 | 3.6% | 4.6% | 4.8% | 4.0% | 0.085 |
| Isolation Forest |  | 0.097 | 0.739 | 3.4% | 10.9% | 10.5% | 5.1% | 0.211 |
| Autoencoder + Isolation Forest |  | 0.071 | 0.710 | 3.6% | 6.8% | 7.0% | 4.6% | 0.141 |

Note: these thresholds were set on validation, and the anomaly scores drift, so they flagged about 3.5% of test traffic instead of 2%. The version 2 split-stream table compares them at a true 2% daily budget.

## Interpretable model: named fields only (no anonymized Vesta columns)

| Model | Features | PR-AUC | ROC-AUC | Actual alert rate | Precision | Recall | Dollar recall | Best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Named raw fields | 19 | 0.256 | 0.801 | 1.7% | 42.4% | 20.2% | 21.2% | 0.292 |
| Named raw + Behavioral | 33 | 0.256 | 0.838 | 1.8% | 38.7% | 20.2% | 22.7% | 0.298 |
| Named raw + Behavioral + Graph | 38 | 0.260 | 0.830 | 1.8% | 39.7% | 21.1% | 24.2% | 0.306 |

## Novel fraud (version 1, superseded): recall on a product's fraud hidden from training

Superseded: the anomaly detectors here flagged about 3.5% of test traffic against LightGBM's 2%, which flatters them. See the version 2 split-stream table for the like-for-like comparison.

| Hidden product | Hidden frauds in test | LightGBM (no anomaly scores) | LightGBM + anomaly scores | Autoencoder | Autoencoder + Isolation Forest |
|---|---:|---:|---:|---:|---:|
| C | 1320 | 0.0% | 0.0% | 3.4% | 10.4% |
| H | 170 | 14.7% | 12.3% | 14.1% | 14.1% |
| R | 221 | 29.4% | 33.0% | 7.2% | 12.2% |
| S | 165 | 21.8% | 21.8% | 22.4% | 30.3% |

## Most common reasons in the final model's alerts (top SHAP contributors)

| Feature | Alerts where it is a top-3 reason |
|---|---:|
| `C13` | 1010 |
| `C1` | 958 |
| `V258` | 612 |
| `C14` | 548 |
| `D1_start` | 387 |
| `C11` | 242 |
| `V257` | 216 |
| `card6` | 156 |
| `DeviceInfo` | 155 |
| `C8` | 132 |
| `card1` | 111 |
| `C7` | 110 |

# Version 2: improvements (train to day 135, same test period)

| Step | PR-AUC | ROC-AUC | Precision @ 2.0% | Recall @ 2.0% | Dollar recall @ 2.0% | Best F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (v1 best) | 0.587 | 0.911 | 74.4% | 44.7% | 37.3% | 0.570 |
| 1. Recent training data | 0.619 | 0.923 | 77.9% | 47.4% | 37.5% | 0.601 |
| 2. + Customer aggregates | 0.613 | 0.921 | 77.4% | 46.8% | 36.5% | 0.590 |
| 3. + Amount-weighted training | 0.609 | 0.920 | 77.0% | 46.6% | 37.2% | 0.593 |

## Cost-based tiers: 2. + Customer aggregates

Assumptions (illustrative): $10 per review, $25 per wrongly blocked customer, block when validation precision is at least 90.0%, reviewers catch every fraud they see. Review when calibrated fraud probability x amount exceeds the review cost.

| Tier | Share of transactions | Precision | Fraud dollars |
|---|---:|---:|---:|
| block | 1.3% | 87.6% | $118,480 |
| review | 6.1% | 18.2% | $263,701 |
| approve | 92.6% |  | $105,281 |

| Policy | Fraud dollars lost | Reviews | False declines | Total cost |
|---|---:|---:|---:|---:|
| no model | $487,462 | 0 | 0 | $487,462 |
| review top 2pct | $309,541 | 1,941 | 0 | $328,951 |
| cost based tiers | $105,281 | 5,674 | 149 | $165,746 |

## Cost-based tiers: 3. + Amount-weighted training

Assumptions (illustrative): $10 per review, $25 per wrongly blocked customer, block when validation precision is at least 90.0%, reviewers catch every fraud they see. Review when calibrated fraud probability x amount exceeds the review cost.

| Tier | Share of transactions | Precision | Fraud dollars |
|---|---:|---:|---:|
| block | 1.4% | 86.9% | $131,391 |
| review | 6.3% | 16.0% | $250,249 |
| approve | 92.3% |  | $105,822 |

| Policy | Fraud dollars lost | Reviews | False declines | Total cost |
|---|---:|---:|---:|---:|
| no model | $487,462 | 0 | 0 | $487,462 |
| review top 2pct | $306,046 | 1,945 | 0 | $325,496 |
| cost based tiers | $105,822 | 5,814 | 169 | $168,187 |

## Split alert stream: LightGBM plus a slice of the 2.0% budget for anomaly scores

The anomaly slice is the top share of each day's transactions that LightGBM did not flag, so every row uses the same budget.

| Anomaly share | Alert rate | Precision | Recall | Dollar recall |
|---|---:|---:|---:|---:|
| none (LightGBM only) | 2.1% | 77.4% | 46.8% | 36.5% |
| 0.25% | 2.1% | 71.6% | 43.8% | 34.3% |
| 0.50% | 2.1% | 65.0% | 39.1% | 30.0% |
| anomaly only (daily top 2%) | 2.0% | 11.6% | 6.7% | 4.4% |

Recall on fraud hidden from training, by anomaly share:

| Hidden product | Hidden frauds | LightGBM only | share 0.25% | share 0.50% | anomaly only (daily top 2%) |
|---|---:|---:|---:|---:|---:|
| C | 1320 | 0.0% | 0.7% | 1.7% | 9.4% |
| H | 170 | 7.6% | 7.6% | 8.2% | 6.5% |
| R | 221 | 30.3% | 27.6% | 26.2% | 14.0% |
| S | 165 | 21.8% | 23.0% | 24.2% | 28.5% |

## Engineered features in the top 50 by gain (v2 model)

| Feature | Rank |
|---|---:|
| `addr1_count_30d` | 5 |
| `email_count_30d` | 6 |
| `card1_uids_30d` | 15 |
| `card1_count_30d` | 20 |
| `uid_amt_sum_7d` | 31 |
| `uid_dist1_mean_prior` | 33 |
| `fp_cards_30d` | 39 |
| `uid_amt_mean_prior` | 40 |
| `uid_amt_sum_1h` | 43 |
| `C13_minus_uid_mean` | 44 |
| `uid_amt_sum_24h` | 46 |
| `uid_D15_mean_prior` | 49 |

# Version 3: feature pruning, CatBoost blend, ECOD (train to day 135, same test period)

| Model | Features | PR-AUC | ROC-AUC | Precision @ 2.0% | Recall @ 2.0% | Dollar recall @ 2.0% | Best F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| lgb_full | 467 | 0.619 | 0.923 | 77.9% | 47.4% | 37.5% | 0.601 |
| lgb_pruned | 150 | 0.614 | 0.920 | 78.0% | 47.1% | 37.5% | 0.596 |
| catboost | 154 | 0.605 | 0.917 | 74.8% | 47.1% | 36.4% | 0.581 |
| lgb_full + catboost, equal weights |  | 0.644 | 0.931 | 80.2% | 48.5% | 37.1% | 0.623 |
| lgb_pruned + catboost, equal weights |  | 0.640 | 0.930 | 80.3% | 48.0% | 37.8% | 0.623 |

Blends average each model's log-odds, standardized on validation. A weight search on validation also picked equal weights. Best blend on validation: lgb_full + catboost, equal weights.

## Speed: full vs pruned LightGBM (same 300 trees, back to back, best of two runs)

| Feature set | Features | Fit (s) | Scoring (µs per transaction) |
|---|---:|---:|---:|
| lgb_full | 467 | 48.7 | 9.2 |
| lgb_pruned | 150 | 41.2 | 7.3 |

Wall-clock fit times from the main runs are not reported: the laptop was on battery and slept during them.

## Cost-based tiers, v3

| Model | Block share | Block precision | Review share | Fraud $ lost | Reviews | False declines | Total cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| lgb_full | 1.3% | 89.0% | 6.2% | $101,186 | 5,701 | 133 | $161,521 |
| lgb_full + catboost, equal weights | 1.6% | 88.5% | 6.2% | $88,575 | 5,774 | 166 | $150,465 |

## Anomaly detectors, v3 (daily top 2.0% queue)

| Detector | PR-AUC | ROC-AUC | Precision | Recall | Hidden C | Hidden H | Hidden R | Hidden S |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Autoencoder | 0.047 | 0.623 | 5.6% | 3.2% | 2.3% | 6.5% | 5.4% | 12.7% |
| Isolation Forest | 0.098 | 0.742 | 17.4% | 10.1% | 14.9% | 7.6% | 14.0% | 49.7% |
| Autoencoder + IF (v2) | 0.076 | 0.716 | 11.6% | 6.7% | 9.4% | 6.5% | 14.0% | 28.5% |
| ECOD | 0.066 | 0.670 | 16.7% | 9.6% | 21.7% | 0.0% | 9.0% | 0.0% |
| IF + ECOD | 0.089 | 0.723 | 20.0% | 11.6% | 24.4% | 1.8% | 12.2% | 11.5% |

Hidden recall here is the share of each product's test fraud in the queue. The detectors never use labels, so no retraining is needed per product.

## Split stream with the best blend

| Stream | Alert rate | Precision | Recall | Dollar recall |
|---|---:|---:|---:|---:|
| blend only | 2.1% | 80.2% | 48.5% | 37.1% |
| blend + Autoencoder + IF (v2) at 0.25% | 2.0% | 74.2% | 43.7% | 33.4% |
| blend + IF + ECOD at 0.25% | 2.0% | 74.3% | 43.7% | 33.7% |

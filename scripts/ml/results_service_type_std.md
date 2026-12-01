# Experiment: `service_type_std` as an ML feature

**Branch:** `bill/ml-service-type-std` (from `janice/ml-pipeline_v2` @ `3975b4a`, merged with `main` @ `5c962c2`)
**Script:** `scripts/ml/compare_service_type_std.py` (run at commit `d6d64db`)
**Dates:** validation Nov 30, 2026; test Dec 1, 2026 (test set scored once)

## Question

Does the standardized service type from PR #21 (`service_type_std`) improve Janice's overdue-prediction model?

## Setup

- Feature tables built in `boston311_bill_dev` (`service_request_features`, `service_request_features_v2`); one added column, `service_type_std`. Nothing written to Janice's datasets, MLOps tables, bucket or Cloud Function.
- Model and settings copied from Janice's selected configuration (PR #18, run `09459683`): gradient boosting, default hyperparameters, positive class weight 3.0, threshold 0.45, combined legacy + new training data.
- Splits from Janice's `split_definition`. Counts match exactly: train 503,652; validation 25,549 (3,887 overdue); test 9,891 (1,440 overdue).
- Two evaluation sets, same opening dates:
  - **Set 1 (closed only):** Janice's method.
  - **Set 2 (all labeled):** also includes cases with a known label that the closed-only rule drops (still open past target, or closed after the cutoff). Validation 28,657 (6,984 overdue); test 12,168 (3,717 overdue).

| Run | Features |
|---|---|
| `v1` | Janice's 9 V1 features (uses `service_type`) |
| `v1_std` | V1 with `service_type_std` instead of `service_type` |
| `v1_both` | V1 plus `service_type_std` |
| `v2_a` | V1 + `zip_code`, `city_council_district`, `weekday_hour` |
| `v2_a_std` | V2-A with `service_type_std` instead of `service_type` |

## Validation results

| Run | Set | Avg. precision | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| v1 | 1 | 0.4416 | 0.7733 | 0.4896 | 0.6159 | 0.5455 |
| v1_std | 1 | 0.4029 | 0.7722 | 0.4898 | 0.6164 | 0.5458 |
| v1_both | 1 | 0.3996 | 0.7687 | 0.4893 | 0.6144 | 0.5448 |
| v2_a | 1 | 0.4370 | 0.7726 | 0.5013 | 0.5045 | 0.5029 |
| v2_a_std | 1 | 0.3962 | 0.7702 | 0.4998 | 0.5289 | 0.5139 |
| v1 | 2 | 0.6368 | 0.8151 | 0.6619 | 0.7026 | 0.6816 |
| v1_std | 2 | 0.5867 | 0.8122 | 0.6619 | 0.7027 | 0.6817 |
| v1_both | 2 | 0.5951 | 0.8110 | 0.6618 | 0.7013 | 0.6810 |
| v2_a | 2 | 0.6339 | 0.8134 | 0.6876 | 0.6183 | 0.6511 |
| v2_a_std | 2 | 0.5825 | 0.8107 | 0.6848 | 0.6436 | 0.6636 |

`v1` reproduces Janice's validation metrics exactly (F1 0.5455, AP 0.4416).

## Test results (Oct 1–23, `v1` and `v1_std` only)

| Run | Set | Avg. precision | ROC-AUC | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|---|---|---|
| v1 | 1 | 0.4101 | 0.7237 | 0.2677 | 0.7292 | 0.3916 | 34.0% |
| v1_std | 1 | 0.3726 | 0.7142 | 0.2676 | 0.7292 | 0.3915 | 34.0% |
| v1 | 2 | 0.5443 | 0.6877 | 0.4702 | 0.6860 | 0.5580 | 34.0% |
| v1_std | 2 | 0.5277 | 0.6900 | 0.4701 | 0.6860 | 0.5579 | 34.0% |

`v1` reproduces Janice's PR #18 test metrics exactly (F1 0.3916, precision 0.2677, AP 0.4101).

## Findings

1. **`service_type_std` does not improve the model.** F1 and the flagged cases are essentially unchanged; average precision is lower in every pairing (−3.9 to −5.1 points on validation, −3.8 and −1.7 on test). Keeping both columns adds nothing.
2. **Likely reason:** the same standardized type behaves differently in each system. For example, Illegal Parking is 54.6% overdue in legacy (median target 36 h) but 7.0% in the new system (72 h). Merging names carries legacy patterns into new-system predictions.
3. **What the model relies on (validation, permutation importance on average precision):** `service_category` (+28 points when shuffled), then `service_type` (+1.6). Time-of-day, month, weekend, `weekday_hour`, zip and district add almost nothing. Shuffling `service_type_std` *improves* average precision (−0.8 / −1.9 points).
4. **Evaluation population:** Set 1 and Set 2 metrics describe different groups of cases, so they are not a model comparison. On the more realistic Set 2, V1's precision is higher (test 0.47 vs 0.27), but its ranking quality is weaker on test (ROC-AUC 0.688 vs 0.724).
5. **Drift over time:** the false-alarm rate rises from 11.5% (validation, Jul–Aug) to 34.0% (test, Oct), and V1 flags 40–45% of October cases. This is the main weakness found.

## Recommendation

- Keep `service_type`; do not replace it with `service_type_std`.
- Report model performance on both evaluation sets.
- Next experiment (separate): train with labels as knowable at each cutoff, including known overdue cases dropped by the closed-only filter (27,793 in training), and consider weighting recent new-system cases. Evaluate on a later held-out window.

## Caveats

- One training run per configuration (deterministic gradient boosting, `random_state=42`); no confidence intervals.
- Set 2 labels reflect outcomes known as of the Nov 30 load.
- The cross-system explanation is supported by the overdue-rate comparison but not proven.

## Reproduce

Results and models are written outside the repo, to `~/boston311-ml-results-bill/service_type_std/`.

```bash
python3 -m venv --system-site-packages /tmp/ml-venv
/tmp/ml-venv/bin/pip install pyarrow db-dtypes google-cloud-bigquery-storage
cd dbt && DBT_DEV_DATASET=boston311_bill_dev dbt build --profiles-dir . --target dev --select +service_request_features_v2 && cd ..
/tmp/ml-venv/bin/python scripts/ml/compare_service_type_std.py --stage check
/tmp/ml-venv/bin/python scripts/ml/compare_service_type_std.py --stage validate
/tmp/ml-venv/bin/python scripts/ml/compare_service_type_std.py --stage test --runs v1,v1_std   # once only
```

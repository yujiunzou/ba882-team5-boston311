# Boston 311 - ML Model Comparison

## 1. Objective

Compare Gradient Boosting and CatBoost for predicting
overdue Boston 311 service requests.

Five model strategies were evaluated using the same
37,385 New System cases from July to November 2026.

## 2. Model Strategies

1. Gradient Boosting - Fixed
2. Gradient Boosting - Monthly Retraining
3. CatBoost - Fixed
4. CatBoost V1 - Monthly Retraining
5. CatBoost Weighted - Monthly Retraining

Fixed models were trained once using 503,652
historical training records.

Monthly models were retrained using the historical
records plus additional eligible New System records
available under each month's training cutoff.

CatBoost Weighted assigns a 3x sample weight to
recent New System training records.

## 3. Model Configuration

CatBoost:
- Iterations: 300
- Depth: 6
- Learning rate: 0.05
- Class weights: [1.0, 3.0]
- Random seed: 42
- All nine V1 features treated as categorical

Gradient Boosting:
- Uses the existing Janice training pipeline
- Positive class weight: 3.0

All models:
- Classification threshold: 0.45
- Evaluated on identical cases and ground-truth labels

## 4. Overall Results

| Model | F1 | AP | ROC-AUC | FPR |
|---|---:|---:|---:|---:|
| GB Fixed | 0.3271 | 0.3072 | 0.6739 | 25.53% |
| GB Monthly | 0.3886 | 0.3460 | 0.7040 | 16.58% |
| CatBoost Fixed | 0.3084 | 0.2709 | 0.6863 | 36.36% |
| CatBoost V1 Monthly | 0.3918 | 0.3625 | 0.7866 | 18.95% |
| CatBoost Weighted Monthly | 0.4006 | 0.3557 | 0.7804 | 18.55% |

## 5. Key Findings

- Monthly retraining outperformed fixed training
  in overall F1 for both model families.
- CatBoost Weighted Monthly achieved the highest
  pooled F1 score (0.4006).
- CatBoost V1 Monthly achieved the highest
  pooled Average Precision (0.3625) and
  ROC-AUC (0.7866).
- GB Monthly had the lowest false positive rate
  among the monthly strategies (16.58%).
- Gradient Boosting performed better in July,
  while CatBoost variants showed stronger
  results in several later months.
- Recent-data weighting did not improve every month.

## 6. Evaluation Design

Monthly evaluation case counts:
- July: 5,739
- August: 5,892
- September: 7,829
- October: 9,625
- November: 8,300

Total: 37,385

Overall metrics were calculated from pooled
individual predictions, not by averaging
monthly F1 scores.

## 7. Reproducibility

Main scripts:
- fixed_model_comparison.py
- janice_monthly_backtest.py
- catboost_monthly_export.py
- compare_all_models.py

Example commands:

    python scripts/ml/fixed_model_comparison.py gb
    python scripts/ml/fixed_model_comparison.py catboost

    python scripts/ml/janice_monthly_backtest.py july

    python scripts/ml/catboost_monthly_export.py july v1
    python scripts/ml/catboost_monthly_export.py july weighted

    python scripts/ml/compare_all_models.py

Run the monthly commands for each month from
July through November before running the final
comparison.

Required dependencies include pandas, scikit-learn,
catboost, and the Google Cloud BigQuery libraries.
The existing ML Cloud Function dependencies are
also needed.

Result files:
- results/final_model_comparison.csv
- results/final_monthly_comparison.csv

Individual prediction CSV files are generated
locally and are not included in this submission.

## 8. Limitations

This is an exploratory historical backtest,
not an untouched prospective test.

Important limitations:
- Evaluation includes cases closed by specified cutoffs.
- Historical deadlines may have been revised later.
- Historical feature and label availability at the
  original prediction time has not been fully audited.
- The same evaluation months informed model selection.
- Performance on future data is not yet established.

A point-in-time data audit and independent future
evaluation are recommended before deployment.

## 9. Deployment Recommendation

Monthly CatBoost is a promising candidate,
but the final choice depends on the priority
assigned to F1, ranking quality, false alarms,
deployment complexity, and independent validation.

No production Cloud Function changes were made
during these experiments.

## 10. Time-Based Threshold Tuning

Thresholds were selected using July-September predictions
and evaluated on October-November cases (17,925 cases).

| Model | Original F1 | Tuned Threshold | Tuned F1 |
|---|---:|---:|---:|
| GB Monthly | 0.3179 | 0.450 | 0.3179 |
| CatBoost V1 Monthly | 0.3683 | 0.550 | 0.4294 |
| CatBoost Weighted Monthly | 0.3726 | 0.525 | 0.3851 |

A second experiment selected thresholds using
July-October and evaluated on November (8,300 cases).

| Model | Original F1 | Rolling Threshold | Rolling F1 |
|---|---:|---:|---:|
| CatBoost V1 | 0.3790 | 0.575 | 0.3501 |
| CatBoost Weighted | 0.3714 | 0.600 | 0.3767 |

Findings:
- Threshold tuning improved CatBoost V1's pooled
  October-November F1, mainly through October.
- The tuned CatBoost V1 threshold reduced November F1.
- Rolling calibration showed inconsistent benefits.
- Threshold selection should not use future test labels.
- Historical label availability and deadline revisions
  still need point-in-time validation.

Recommendation:
Keep threshold calibration as an experimental finding.
Do not deploy dynamic thresholds without further
independent time-based validation.

## 11. Top-K Risk Prioritization

We evaluated three monthly retrained models for
risk-based case prioritization:

- Gradient Boosting Monthly
- CatBoost V1 Monthly
- CatBoost Weighted Monthly

Cases were ranked by predicted probability within
each month. The top 5%, 10%, and 20% were selected
independently for July-November.

All three models used the same 37,385 evaluation cases.

### Overall Top-K Results

| Metric | GB Monthly | CatBoost V1 | CatBoost Weighted |
|---|---:|---:|---:|
| Precision@5% | 56.28% | 51.26% | 50.61% |
| Precision@10% | 42.01% | 46.15% | 45.96% |
| Precision@20% | 32.43% | 36.52% | 34.07% |
| Recall@20% | 51.63% | 58.14% | 54.25% |
| Lift@10% | 3.34x | 3.67x | 3.66x |

### Key Findings

- Gradient Boosting performed best at Top 5%.
- CatBoost V1 achieved the best pooled
  Precision@10%, Precision@20%, and Recall@20%.
- At Top 10%, CatBoost V1 identified 1,726
  overdue cases among 3,740 selected cases,
  compared with 1,571 for Gradient Boosting.
- CatBoost Weighted had the highest overall F1,
  but CatBoost V1 performed better for the
  Top 10% and Top 20% prioritization objectives.
- Model selection should consider the operational
  review capacity, not just classification F1.

### Reproducibility

Run:

    python scripts/ml/topk_model_evaluation.py

Results:
- results/topk_overall_comparison.csv
- results/topk_monthly_comparison.csv

### Limitations

Evaluation includes cases closed by specified
cutoffs rather than all cases at opening time.

Results represent historical ranking performance
on the evaluated cohort, not proven prospective
operational performance.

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

import sys
from pathlib import Path

import pandas as pd
from google.cloud import bigquery
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(
    0, str(ROOT / "functions" / "ml-train-model")
)

import main as ml

FEATURES = ml.FEATURE_SETS["v1"]

MONTHS = [
    ("july", "2026-07-01", "2026-07-16",
     "2026-08-01", 5739),
    ("august", "2026-08-01", "2026-08-16",
     "2026-09-01", 5892),
    ("september", "2026-09-01", "2026-09-16",
     "2026-10-01", 7829),
    ("october", "2026-10-01", "2026-10-24",
     "2026-11-01", 9625),
    ("november", "2026-11-01", "2026-11-16",
     "2026-12-01", 8300),
]

model_type = (
    sys.argv[1].lower()
    if len(sys.argv) > 1
    else "gb"
)

if model_type not in ("gb", "catboost"):
    raise SystemExit("Use: gb or catboost")

config = {
    "project_id": "ba882-team5-project",
    "feature_dataset": "boston311_janice_dev",
    "feature_table": "service_request_features",
    "location": "us-central1",
    "training_scope": "combined",
    "feature_columns": FEATURES,
}

print("Loading historical training data...", flush=True)

history = ml.load_dataset(config)
train = history[
    history["dataset_split"] == "train"
].copy()

train = train.sort_values(
    "service_request_key"
).reset_index(drop=True)

assert len(train) == 503652

# Load exactly the same monthly evaluation cases.
client = bigquery.Client(
    project=config["project_id"],
    location=config["location"]
)

columns = ", ".join(FEATURES)

queries = []

for month, start, end, cutoff, expected in MONTHS:
    queries.append(f"""
        SELECT
            service_request_key,
            opened_date,
            {columns},
            overdue_label,
            '{month}' AS month
        FROM
            `ba882-team5-project.boston311_janice_dev.service_request_features`
        WHERE
            source_system = 'new'
            AND is_training_eligible = TRUE
            AND is_closed = TRUE
            AND opened_date >= DATE '{start}'
            AND opened_date < DATE '{end}'
            AND closed_at < DATETIME '{cutoff}'
    """)

query = "\nUNION ALL\n".join(queries)

test = client.query(query).result().to_dataframe(
    create_bqstorage_client=True
)

test = test.sort_values(
    ["opened_date", "service_request_key"]
).reset_index(drop=True)

print("\n=== DATASET ===")
print("Training:", len(train))
print("Evaluation:", len(test))

assert len(test) == 37385
assert train["service_request_key"].is_unique
assert test["service_request_key"].is_unique
assert not test["service_request_key"].isin(
    train["service_request_key"]
).any()

for month, start, end, cutoff, expected in MONTHS:
    actual = (test["month"] == month).sum()
    assert actual == expected, (
        f"{month}: expected {expected}, got {actual}"
    )
    print(f"{month}: {actual}")

X_train = train[FEATURES].copy()
X_test = test[FEATURES].copy()

y_train = train["overdue_label"].astype(int)
y_test = test["overdue_label"].astype(int)

# Train the fixed model once.
if model_type == "gb":
    print("\nTraining Fixed Gradient Boosting...")

    model = ml.build_pipeline(
        "gradient_boosting",
        FEATURES,
        {}
    )

    model = ml.train_model(
        model,
        X_train,
        y_train,
        positive_class_weight=3.0
    )

else:
    from catboost import CatBoostClassifier

    print("\nTraining Fixed CatBoost...")

    for col in FEATURES:
        X_train[col] = (
            X_train[col]
            .fillna("(unknown)")
            .astype(str)
        )
        X_test[col] = (
            X_test[col]
            .fillna("(unknown)")
            .astype(str)
        )

    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        class_weights=[1.0, 3.0],
        cat_features=FEATURES,
        random_seed=42,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )

    model.fit(X_train, y_train)

# Predict all five months.
prob = model.predict_proba(X_test)[:, 1]
pred = (prob >= 0.45).astype(int)

results = pd.DataFrame({
    "service_request_key": test[
        "service_request_key"
    ],
    "month": test["month"],
    "actual": y_test,
    "probability": prob,
    "predicted": pred,
    "model": model_type,
    "training_mode": "fixed",
})

output_dir = ROOT / "scripts" / "ml" / "results"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = (
    output_dir
    / f"fixed_{model_type}_predictions.csv"
)

results.to_csv(output_file, index=False)

# Calculate metrics from individual predictions.
def report(label, df):
    y = df["actual"]
    p = df["predicted"]
    scores = df["probability"]

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    print(f"\n=== {label} ===")
    print("cases:", len(df))
    print("f1:", round(f1_score(y, p), 4))
    print("precision:", round(
        precision_score(y, p, zero_division=0), 4
    ))
    print("recall:", round(
        recall_score(y, p, zero_division=0), 4
    ))
    print("average_precision:", round(
        average_precision_score(y, scores), 4
    ))
    print("roc_auc:", round(
        roc_auc_score(y, scores), 4
    ))
    print("false_alarm_rate:", f"{fp/(fp+tn):.2%}")
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}")

for month, *_ in MONTHS:
    report(
        month.upper(),
        results[results["month"] == month]
    )

report("OVERALL JULY-NOVEMBER", results)

print("\nPredictions saved to:", output_file)
print("Fixed model experiment completed!")

from pathlib import Path
from math import ceil

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "scripts" / "ml" / "results"

MONTHS = [
    "july", "august", "september",
    "october", "november"
]

EXPECTED = {
    "july": 5739,
    "august": 5892,
    "september": 7829,
    "october": 9625,
    "november": 8300,
}

TOP_PCTS = [0.05, 0.10, 0.20]


def load_predictions(path):
    df = pd.read_csv(
        path,
        dtype={"service_request_key": "string"}
    )

    required = {
        "service_request_key",
        "month",
        "actual",
        "probability",
    }

    assert required.issubset(df.columns), path
    assert not df[list(required)].isna().any().any()
    assert df["service_request_key"].is_unique

    df["actual"] = df["actual"].astype(int)
    df["probability"] = pd.to_numeric(
        df["probability"]
    )

    assert df["actual"].isin([0, 1]).all()
    assert df["probability"].between(0, 1).all()

    return df


models = {
    "GB Monthly": load_predictions(
        FOLDER / "monthly_gb_predictions.csv"
    )
}

for variant, name in [
    ("v1", "CatBoost V1 Monthly"),
    ("weighted", "CatBoost Weighted Monthly")
]:
    frames = []

    for month in MONTHS:
        path = FOLDER / (
            f"monthly_catboost_{variant}_"
            f"{month}_predictions.csv"
        )
        frames.append(load_predictions(path))

    models[name] = pd.concat(
        frames, ignore_index=True
    )


# Verify all models have the same cases and labels.
baseline = (
    models["GB Monthly"][
        ["service_request_key", "month", "actual"]
    ]
    .sort_values("service_request_key")
    .reset_index(drop=True)
)

for name, df in models.items():
    assert len(df) == 37385
    assert df["service_request_key"].is_unique

    for month, expected in EXPECTED.items():
        assert (df["month"] == month).sum() == expected

    check = (
        df[["service_request_key", "month", "actual"]]
        .sort_values("service_request_key")
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        baseline, check, check_dtype=False
    )

    print(f"{name}: 37385 cases verified")

print("\nALL MODEL DATASETS MATCH!")


# Rank cases independently within each month.
monthly_rows = []

for name, df in models.items():
    for month in MONTHS:
        subset = df[df["month"] == month].copy()

        ranked = subset.sort_values(
            ["probability", "service_request_key"],
            ascending=[False, True],
            kind="mergesort"
        )

        total_cases = len(ranked)
        total_overdue = int(ranked["actual"].sum())

        assert total_overdue > 0

        base_rate = total_overdue / total_cases

        for pct in TOP_PCTS:
            k = ceil(total_cases * pct)

            selected = ranked.head(k)
            found_overdue = int(
                selected["actual"].sum()
            )

            precision = found_overdue / k
            recall = found_overdue / total_overdue
            lift = precision / base_rate

            monthly_rows.append({
                "Model": name,
                "Month": month,
                "Top_Pct": int(pct * 100),
                "Total_Cases": total_cases,
                "Total_Overdue": total_overdue,
                "Selected_Cases": k,
                "Found_Overdue": found_overdue,
                "Base_Rate": base_rate,
                "Precision_at_K": precision,
                "Recall_at_K": recall,
                "Lift_at_K": lift,
            })


monthly = pd.DataFrame(monthly_rows)


# Pool the selected cases from all five months.
# Each month retains its own Top-K ranking.
overall_rows = []

for (name, pct), group in monthly.groupby(
    ["Model", "Top_Pct"], sort=False
):
    total_cases = int(group["Total_Cases"].sum())
    total_overdue = int(group["Total_Overdue"].sum())
    selected_cases = int(
        group["Selected_Cases"].sum()
    )
    found_overdue = int(
        group["Found_Overdue"].sum()
    )

    precision = found_overdue / selected_cases
    recall = found_overdue / total_overdue
    base_rate = total_overdue / total_cases

    overall_rows.append({
        "Model": name,
        "Top_Pct": pct,
        "Total_Cases": total_cases,
        "Selected_Cases": selected_cases,
        "Found_Overdue": found_overdue,
        "Precision_at_K": precision,
        "Recall_at_K": recall,
        "Lift_at_K": precision / base_rate,
    })

overall = pd.DataFrame(overall_rows)


print("\n=== OVERALL TOP-K COMPARISON ===")

print(
    overall[
        [
            "Model",
            "Top_Pct",
            "Selected_Cases",
            "Found_Overdue",
            "Precision_at_K",
            "Recall_at_K",
            "Lift_at_K",
        ]
    ].round(4).to_string(index=False)
)


print("\n=== PRECISION AT TOP 10% BY MONTH ===")

top10 = monthly[
    monthly["Top_Pct"] == 10
]

pivot = top10.pivot(
    index="Month",
    columns="Model",
    values="Precision_at_K"
)

print(
    pivot.reindex(MONTHS)
    .round(4)
    .to_string()
)


print("\n=== STAKEHOLDER SUMMARY ===")

for name in models:
    group = overall[
        overall["Model"] == name
    ].set_index("Top_Pct")

    print(f"\n{name}")
    for pct in [5, 10, 20]:
        row = group.loc[pct]
        print(
            f"Top {pct}%: "
            f"Precision={row['Precision_at_K']:.2%}, "
            f"Recall={row['Recall_at_K']:.2%}, "
            f"Lift={row['Lift_at_K']:.2f}x"
        )


monthly_file = (
    FOLDER / "topk_monthly_comparison.csv"
)
overall_file = (
    FOLDER / "topk_overall_comparison.csv"
)

monthly.to_csv(monthly_file, index=False)
overall.to_csv(overall_file, index=False)

print("\nSaved:", monthly_file)
print("Saved:", overall_file)
print("\nTOP-K EVALUATION COMPLETED!")

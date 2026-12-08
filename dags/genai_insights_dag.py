import os
import sys

from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow.sdk import dag, task


sys.path.insert(0, str(Path(__file__).resolve().parent))


def get_settings():
    target = os.getenv("DBT_TARGET", "dev")

    if target not in ("dev", "prod"):
        raise ValueError(f"Unsupported DBT_TARGET: {target}")

    default_dataset = (
        "boston311_analytics"
        if target == "prod"
        else "boston311_janice_dev"
    )

    return {
        "project": os.getenv(
            "GENAI_PROJECT_ID",
            "ba882-team5-project",
        ),
        "dataset": os.getenv(
            "GENAI_DATASET",
            default_dataset,
        ),
        "location": os.getenv(
            "GENAI_LOCATION",
            "global",
        ),
        "model": os.getenv(
            "GENAI_MODEL",
            "gemini-3.5-flash-lite",
        ),
    }


@dag(
    dag_id="boston311_genai_insights",
    description="Generate weekly Boston 311 operational insights",
    start_date=datetime(2026, 12, 7, tzinfo=timezone.utc),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "team5",
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    },
    tags=["boston311", "genai", "analytics"],
)
def genai_insights_pipeline():

    @task(task_id="extract_weekly_metrics")
    def extract():

        from genai.weekly_metrics import extract_weekly_metrics

        settings = get_settings()

        return extract_weekly_metrics(
            project=settings["project"],
            dataset=settings["dataset"],
        )

    @task(task_id="generate_genai_insights")
    def generate(metrics):

        from genai.generate_insights import generate_insights

        settings = get_settings()

        return generate_insights(
            project=settings["project"],
            location=settings["location"],
            model=settings["model"],
            metrics=metrics,
        )

    @task(task_id="validate_insights")
    def validate(insights):

        from genai.generate_insights import validate_insights

        result = dict(insights)
        model_name = result.pop("model_name")

        validated = validate_insights(result)

        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Missing model name")

        validated["model_name"] = model_name

        return validated

    @task(task_id="save_to_bigquery")
    def save(metrics, insights):

        from genai.storage import save_insights

        settings = get_settings()

        return save_insights(
            project=settings["project"],
            dataset=settings["dataset"],
            metrics=metrics,
            insights=insights,
        )

    metrics = extract()
    insights = generate(metrics)
    validated = validate(insights)

    save(metrics, validated)


genai_insights_pipeline()

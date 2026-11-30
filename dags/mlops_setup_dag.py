"""Initialize or additively migrate the Boston 311 five-table MLOps schema."""

import os
from pathlib import Path

import pendulum
from airflow.sdk import dag, task


@dag(
    dag_id="boston311_mlops_schema_setup",
    description="Create and additively migrate the Boston 311 MLOps schema",
    schedule=None,
    start_date=pendulum.datetime(2026, 11, 28, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    tags=["boston311", "mlops", "setup"],
)
def mlops_schema_setup():

    @task
    def create_schema():
        from google.cloud import bigquery

        project = os.environ["MLOPS_PROJECT_ID"]
        dataset_id = os.environ["MLOPS_DATASET"]
        location = os.environ["MLOPS_LOCATION"]
        client = bigquery.Client(project=project, location=location)

        dataset = bigquery.Dataset(f"{project}.{dataset_id}")
        dataset.location = location
        client.create_dataset(dataset, exists_ok=True)

        sql_path = Path(__file__).resolve().parents[1] / "scripts" / "mlops" / "create_metadata_tables.sql"
        ddl = sql_path.read_text(encoding="utf-8")
        ddl = ddl.replace("__PROJECT_ID__", project).replace("__MLOPS_DATASET__", dataset_id)
        statements = [statement.strip() for statement in ddl.split(";") if statement.strip()]
        for statement in statements:
            client.query(statement).result()
        return {"dataset": f"{project}.{dataset_id}", "table_count": 5, "ddl_statements": len(statements)}

    create_schema()


mlops_schema_setup()

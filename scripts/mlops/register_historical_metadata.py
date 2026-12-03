"""
Register historical Boston 311 ML metadata in BigQuery.

Registration order:
    dataset -> training_run -> model

Existing records are preserved.
All three MERGE statements execute in one transaction.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from google.cloud import bigquery


PROJECT_ID = os.environ["MLOPS_PROJECT_ID"]
DATASET = os.environ["MLOPS_DATASET"]
LOCATION = os.environ["MLOPS_LOCATION"]

REGISTRATION_DIR = (
    Path.home()
    / "boston311-ml-results"
    / "registration"
)

TABLE_CONFIG = {
    "dataset": {
        "filename": "registration_datasets.json",
        "key": "dataset_id",
        "expected_records": 5,
    },
    "training_run": {
        "filename": "registration_training_runs.json",
        "key": "run_id",
        "expected_records": 22,
    },
    "model": {
        "filename": "registration_models.json",
        "key": "model_id",
        "expected_records": 1,
    },
}

TYPE_MAPPING = {
    "STRING": "STRING",
    "INTEGER": "INT64",
    "INT64": "INT64",
    "FLOAT": "FLOAT64",
    "FLOAT64": "FLOAT64",
    "BOOLEAN": "BOOL",
    "BOOL": "BOOL",
    "TIMESTAMP": "TIMESTAMP",
}


def load_records(table_name):

    config = TABLE_CONFIG[table_name]

    path = REGISTRATION_DIR / config["filename"]

    records = json.loads(path.read_text())

    if len(records) != config["expected_records"]:
        raise ValueError(
            f"Unexpected record count: {table_name}"
        )

    keys = [
        record[config["key"]]
        for record in records
    ]

    if len(keys) != len(set(keys)):
        raise ValueError(
            f"Duplicate identifiers: {table_name}"
        )

    return records


def build_parameter(name, field, value):

    if field.mode == "REPEATED":

        return (
            bigquery.ArrayQueryParameter(
                name,
                TYPE_MAPPING[field.field_type],
                value,
            ),
            f"@{name}",
        )

    if field.field_type == "JSON":

        serialized = (
            json.dumps(value, allow_nan=False)
            if value is not None
            else None
        )

        return (
            bigquery.ScalarQueryParameter(
                name,
                "STRING",
                serialized,
            ),
            f"PARSE_JSON(@{name})",
        )

    parameter_type = TYPE_MAPPING[field.field_type]

    if parameter_type == "TIMESTAMP" and value is not None:
        value = datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    return (
        bigquery.ScalarQueryParameter(
            name,
            parameter_type,
            value,
        ),
        f"@{name}",
    )


def build_merge(client, table_name, records):

    table_id = (
        f"{PROJECT_ID}.{DATASET}.{table_name}"
    )

    table = client.get_table(table_id)

    schema = table.schema

    key = TABLE_CONFIG[table_name]["key"]

    columns = [
        field.name for field in schema
    ]

    parameters = []
    source_queries = []

    for index, record in enumerate(records):

        if set(record) != set(columns):
            raise ValueError(
                f"Schema mismatch: {table_name}"
            )

        expressions = []

        for field in schema:

            name = (
                f"{table_name}_{index}_{field.name}"
            )

            parameter, expression = build_parameter(
                name,
                field,
                record[field.name],
            )

            parameters.append(parameter)

            expressions.append(
                f"{expression} AS `{field.name}`"
            )

        source_queries.append(
            "SELECT " + ", ".join(expressions)
        )

    source_sql = "\nUNION ALL\n".join(
        source_queries
    )

    insert_columns = ", ".join(
        f"`{column}`" for column in columns
    )

    insert_values = ", ".join(
        f"S.`{column}`" for column in columns
    )

    sql = f"""
        MERGE `{table_id}` AS T

        USING (
            {source_sql}
        ) AS S

        ON T.`{key}` = S.`{key}`

        WHEN NOT MATCHED THEN

            INSERT ({insert_columns})

            VALUES ({insert_values});
    """

    return sql, parameters


def validate_relationships(records):

    dataset_ids = {
        record["dataset_id"]
        for record in records["dataset"]
    }

    run_ids = {
        record["run_id"]
        for record in records["training_run"]
    }

    for record in records["training_run"]:

        if record["dataset_id"] not in dataset_ids:
            raise ValueError(
                "Training run references unknown dataset"
            )

    for record in records["model"]:

        if record["run_id"] not in run_ids:
            raise ValueError(
                "Model references unknown training run"
            )

        if record["model_status"] != "candidate":
            raise ValueError(
                "Historical model must be a candidate"
            )

        if record["promotion_eligible"] is not False:
            raise ValueError(
                "Historical candidate cannot be promoted"
            )

        if record["traffic_weight"] != 0.0:
            raise ValueError(
                "Historical candidate must have zero traffic"
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute registration. Default: dry run.",
    )

    args = parser.parse_args()

    if (
        PROJECT_ID != "ba882-team5-project"
        or DATASET != "boston311_janice_mlops"
    ):
        raise ValueError(
            "Historical registration is restricted "
            "to the isolated development dataset"
        )

    client = bigquery.Client(
        project=PROJECT_ID,
        location=LOCATION,
    )

    records = {
        table_name: load_records(table_name)
        for table_name in TABLE_CONFIG
    }

    validate_relationships(records)

    print("PASS: Registration relationships verified")

    statements = []
    parameters = []

    for table_name, table_records in records.items():

        sql, table_parameters = build_merge(
            client,
            table_name,
            table_records,
        )

        statements.append(sql)
        parameters.extend(table_parameters)

        print(
            f"Prepared {table_name}: "
            f"{len(table_records)} records"
        )

        if not args.execute:

            job_config = bigquery.QueryJobConfig(
                dry_run=True,
                use_query_cache=False,
                query_parameters=table_parameters,
            )

            client.query(
                sql,
                job_config=job_config,
                location=LOCATION,
            )

            print(f"PASS: {table_name} dry run")

    if not args.execute:

        print("\nPASS: All MERGE dry runs completed")
        print("No BigQuery data was modified.")
        return

    transaction_sql = (
        "BEGIN TRANSACTION;\n"
        + "\n".join(statements)
        + "\nCOMMIT TRANSACTION;"
    )

    job_config = bigquery.QueryJobConfig(
        query_parameters=parameters,
    )

    job = client.query(
        transaction_sql,
        job_config=job_config,
        location=LOCATION,
    )

    print("\nBigQuery job ID:", job.job_id)

    job.result()

    print("PASS: Historical registration committed")


if __name__ == "__main__":
    main()

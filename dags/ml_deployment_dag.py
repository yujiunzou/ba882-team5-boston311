"""Record deployment of an independently approved production model version."""

import os

import pendulum
from airflow.exceptions import AirflowFailException
from airflow.sdk import dag, task


@dag(
    dag_id="boston311_ml_deployment",
    description="Activate a previously promoted Boston 311 model version",
    schedule=None,
    start_date=pendulum.datetime(2026, 11, 28, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    tags=["boston311", "mlops", "deployment"],
)
def deploy_model():

    @task
    def register_deployment(**context):
        from google.cloud import bigquery

        project = os.environ["MLOPS_PROJECT_ID"]
        dataset = os.environ["MLOPS_DATASET"]
        location = os.environ["MLOPS_LOCATION"]
        model_bucket = os.environ["ML_ARTIFACT_BUCKET"]
        endpoint = os.environ["MLOPS_PREDICTION_ENDPOINT_URL"]
        version_id = (context.get("dag_run").conf or {}).get("model_version_id")
        if not version_id:
            raise AirflowFailException("model_version_id is required in DAG run configuration")

        client = bigquery.Client(project=project, location=location)
        query = f"""
        SELECT model_id, artifact_path
        FROM `{project}.{dataset}.model_version`
        WHERE model_version_id=@version_id AND status='production'
        """
        cfg = bigquery.QueryJobConfig(query_parameters=[bigquery.ScalarQueryParameter("version_id", "STRING", version_id)])
        rows = list(client.query(query, job_config=cfg).result())
        if len(rows) != 1:
            raise AirflowFailException("Requested version is missing or is not production")
        artifact = rows[0].artifact_path
        if not artifact or not artifact.startswith(f"gs://{model_bucket}/models/"):
            raise AirflowFailException("Model artifact is outside the configured artifact bucket")

        # A transaction makes traffic cutover and deployment logging atomic.
        deployment_id = f"deployment-{version_id}"
        statement = f"""
        BEGIN TRANSACTION;
        ASSERT (SELECT COUNT(*)=1 FROM `{project}.{dataset}.model_version`
          WHERE model_version_id=@version_id AND status='production')
          AS 'Only a production model version can be deployed';
        UPDATE `{project}.{dataset}.deployment`
          SET traffic_split=0.0, status='archived'
          WHERE traffic_split>0 AND (status='active' OR status IS NULL);
        MERGE `{project}.{dataset}.deployment` t
        USING (SELECT @deployment_id deployment_id) s ON t.deployment_id=s.deployment_id
        WHEN MATCHED THEN UPDATE SET traffic_split=1.0, status='active', deployed_at=CURRENT_TIMESTAMP()
        WHEN NOT MATCHED THEN INSERT
          (deployment_id,model_version_id,endpoint_url,traffic_split,deployed_at,status,notes)
        VALUES (@deployment_id,@version_id,@endpoint,1.0,CURRENT_TIMESTAMP(),'active',@artifact);
        COMMIT TRANSACTION;
        """
        params = [
            bigquery.ScalarQueryParameter("version_id", "STRING", version_id),
            bigquery.ScalarQueryParameter("deployment_id", "STRING", deployment_id),
            bigquery.ScalarQueryParameter("endpoint", "STRING", endpoint),
            bigquery.ScalarQueryParameter("artifact", "STRING", artifact),
        ]
        client.query(statement, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        return {"deployment_id": deployment_id, "model_version_id": version_id, "status": "active"}

    register_deployment()


deploy_model()

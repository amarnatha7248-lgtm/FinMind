"""
Nightly DAG: ingest raw transactions → feature engineering → refresh vector store.
Runs at 01:00 IST every day.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from airflow.operators.python import PythonOperator


DEFAULT_ARGS = {
    "owner": "finmind-p1",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
}

with DAG(
    dag_id="nightly_pipeline",
    default_args=DEFAULT_ARGS,
    description="Nightly transaction ingestion and feature refresh",
    schedule_interval="30 19 * * *",  # 01:00 IST = 19:30 UTC
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["finmind", "nightly"],
) as dag:

    ingest = SparkSubmitOperator(
        task_id="ingest_transactions",
        application="data_pipeline/spark_jobs/ingest_transactions.py",
        conn_id="spark_default",
        application_args=["--input", "/data/raw/transactions/", "--output", "/data/processed/transactions/"],
    )

    feature_eng = SparkSubmitOperator(
        task_id="feature_engineering",
        application="data_pipeline/spark_jobs/feature_engineering.py",
        conn_id="spark_default",
        application_args=["--input", "/data/processed/transactions/", "--output", "/data/features/user_features/"],
    )

    def trigger_vectorstore_refresh(**kwargs):
        import requests
        resp = requests.post("http://api:8000/internal/refresh-vectorstore")
        resp.raise_for_status()

    refresh_vs = PythonOperator(
        task_id="refresh_vectorstore",
        python_callable=trigger_vectorstore_refresh,
    )

    ingest >> feature_eng >> refresh_vs

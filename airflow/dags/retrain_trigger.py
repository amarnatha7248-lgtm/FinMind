"""
Retraining trigger DAG: checks model drift metrics weekly and fires a fine-tune job
if performance drops below threshold.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.dummy import DummyOperator


DEFAULT_ARGS = {
    "owner": "finmind-p1",
    "retries": 1,
    "retry_delay": timedelta(minutes=10),
}

DRIFT_THRESHOLD = 0.05  # retrain if accuracy drops by more than 5 %


def check_model_drift(**kwargs) -> str:
    """Returns branch task_id based on drift check."""
    # TODO: replace with real metric pull from MLflow/monitoring store
    current_accuracy = 0.91
    baseline_accuracy = 0.95
    drift = baseline_accuracy - current_accuracy
    if drift >= DRIFT_THRESHOLD:
        return "trigger_finetuning"
    return "skip_retrain"


def trigger_finetuning(**kwargs):
    import subprocess
    subprocess.run(
        ["python", "model_training/finetune/train.py", "--config", "model_training/finetune/config.yaml"],
        check=True,
    )


with DAG(
    dag_id="retrain_trigger",
    default_args=DEFAULT_ARGS,
    description="Weekly model drift check and conditional fine-tune",
    schedule_interval="@weekly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["finmind", "ml"],
) as dag:

    branch = BranchPythonOperator(
        task_id="check_drift",
        python_callable=check_model_drift,
    )

    retrain = PythonOperator(
        task_id="trigger_finetuning",
        python_callable=trigger_finetuning,
    )

    skip = DummyOperator(task_id="skip_retrain")

    branch >> [retrain, skip]

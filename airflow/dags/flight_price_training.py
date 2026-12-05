from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator


with DAG(
    dag_id="flight_price_model_retraining",
    description="Validate flight data, retrain the regression model, and log it to MLflow.",
    start_date=datetime(2024, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    tags=["travel", "regression", "mlflow"],
) as dag:
    train_and_log_model = BashOperator(
        task_id="train_and_log_model",
        bash_command="python /opt/project/flight_price_regression/train_model.py",
        append_env=True,
    )

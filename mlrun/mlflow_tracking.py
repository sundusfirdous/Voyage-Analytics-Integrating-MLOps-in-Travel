import os
from pathlib import Path

import mlflow

TRACKING_DB = Path(__file__).resolve().parent / "mlflow.db"
DEFAULT_TRACKING_URI = f"sqlite:///{TRACKING_DB.as_posix()}"


def configure_tracking(experiment_name: str) -> str:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    if tracking_uri.startswith("sqlite:///"):
        TRACKING_DB.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def log_event(
    experiment_name: str,
    run_name: str,
    *,
    params: dict[str, str | int | float | bool],
    metrics: dict[str, float],
    tags: dict[str, str],
    artifacts: tuple[Path, ...] = (),
) -> None:
    configure_tracking(experiment_name)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(tags)
        if params:
            mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        for artifact in artifacts:
            mlflow.log_artifact(str(artifact))

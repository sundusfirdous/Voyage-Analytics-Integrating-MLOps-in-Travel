import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from mlrun.mlflow_tracking import configure_tracking


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "flights.csv"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "flight_price_model_pipeline.joblib"
CATEGORICAL_FEATURES = ("from", "to", "flightType", "agency")
NUMERIC_FEATURES = ("time", "distance")
FEATURE_COLUMNS = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)
TARGET_COLUMN = "price"
REQUIRED_COLUMNS = (*FEATURE_COLUMNS, TARGET_COLUMN)
EXPERIMENT_NAME = "Travel_Price_Prediction"


def prepare_training_data(source: pd.DataFrame) -> pd.DataFrame:
    missing_columns = set(REQUIRED_COLUMNS) - set(source.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Flight data is missing required columns: {missing}.")

    data = source.loc[:, REQUIRED_COLUMNS].copy()
    for column in (*NUMERIC_FEATURES, TARGET_COLUMN):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in CATEGORICAL_FEATURES:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    data = data.dropna(subset=list(REQUIRED_COLUMNS))
    data = data.loc[
        np.isfinite(data.loc[:, (*NUMERIC_FEATURES, TARGET_COLUMN)]).all(axis=1)
        & data[TARGET_COLUMN].gt(0)
        & data["time"].ge(0)
        & data["distance"].ge(0)
    ].copy()

    if len(data) < 10:
        raise ValueError("At least 10 valid flight records are required for training.")

    return data


def build_pipeline(n_estimators: int = 30) -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL_FEATURES)),
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    max_depth=16,
                    min_samples_leaf=4,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )


def fit_and_evaluate(
    source: pd.DataFrame,
    n_estimators: int = 30,
) -> tuple[Pipeline, dict[str, float], int]:
    data = prepare_training_data(source)
    features = data.loc[:, FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    model = build_pipeline(n_estimators=n_estimators)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    mse = float(mean_squared_error(y_test, predictions))
    metrics = {
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    return model, metrics, len(data)


def train_model(
    data_path: Path | str | None = None,
    model_path: Path | str | None = None,
    n_estimators: int = 30,
) -> dict[str, Any]:
    resolved_data_path = Path(
        data_path or os.environ.get("FLIGHT_DATA_PATH", DEFAULT_DATA_PATH)
    )
    resolved_model_path = Path(
        model_path or os.environ.get("FLIGHT_MODEL_PATH", DEFAULT_MODEL_PATH)
    )
    data = pd.read_csv(resolved_data_path)
    model, metrics, training_records = fit_and_evaluate(data, n_estimators)
    configure_tracking(EXPERIMENT_NAME)

    with mlflow.start_run(run_name="flight_price_random_forest") as run:
        mlflow.set_tags(
            {
                "component": "flight-price",
                "event_type": "training",
                "model_family": "random_forest",
            }
        )
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": 16,
                "min_samples_leaf": 4,
                "test_size": 0.2,
                "random_state": 42,
                "training_records": training_records,
                "features": ", ".join(FEATURE_COLUMNS),
            }
        )
        mlflow.log_metrics(metrics)
        resolved_model_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=resolved_model_path.parent,
            prefix=f".{resolved_model_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_model_path = Path(temporary_file.name)
        try:
            joblib.dump(model, temporary_model_path)
            os.replace(temporary_model_path, resolved_model_path)
        finally:
            if temporary_model_path.exists():
                temporary_model_path.unlink()
        mlflow.log_artifact(str(resolved_model_path), artifact_path="joblib_bundle")
        mlflow.sklearn.log_model(
            model,
            name="flight-price-regressor",
            registered_model_name="FlightPriceRegressor",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    return {
        "model_path": str(resolved_model_path),
        "run_id": run.info.run_id,
        "training_records": training_records,
        **metrics,
    }


if __name__ == "__main__":
    result = train_model()
    for key, value in result.items():
        print(f"{key}: {value}")

import math
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from flask import Flask, jsonify, request

from mlrun.mlflow_tracking import log_event


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = APP_DIR / "flight_price_model_pipeline.joblib"
CATEGORICAL_FIELDS = ("from", "to", "flightType", "agency")
NUMERIC_FIELDS = ("time", "distance")
REQUIRED_FIELDS = (*CATEGORICAL_FIELDS, *NUMERIC_FIELDS)


def _validate_payload(payload: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."

    missing = [field for field in REQUIRED_FIELDS if field not in payload]
    if missing:
        return None, f"Missing required field(s): {', '.join(missing)}."

    normalized: dict[str, Any] = {}
    for field in CATEGORICAL_FIELDS:
        value = payload[field]
        if not isinstance(value, str) or not value.strip():
            return None, f"'{field}' must be a non-empty string."
        normalized[field] = value.strip()

    for field in NUMERIC_FIELDS:
        value = payload[field]
        if isinstance(value, bool):
            return None, f"'{field}' must be a finite non-negative number."
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return None, f"'{field}' must be a finite non-negative number."
        if not math.isfinite(numeric_value) or numeric_value < 0:
            return None, f"'{field}' must be a finite non-negative number."
        normalized[field] = numeric_value

    return normalized, None


def _validate_trained_categories(model: Any, payload: dict[str, Any]) -> str | None:
    model_steps = getattr(model, "named_steps", None)
    if model_steps is None:
        return None

    encoder = model_steps["preprocessing"].named_transformers_["categorical"]
    unsupported = [
        field
        for field, categories in zip(CATEGORICAL_FIELDS, encoder.categories_)
        if payload[field] not in categories
    ]
    if unsupported:
        return f"Unsupported category value(s) for: {', '.join(unsupported)}."
    return None


def create_app(
    model: Any | None = None,
    model_path: str | Path | None = None,
) -> Flask:
    app = Flask(__name__)
    app.config["MODEL"] = model
    app.config["MODEL_PATH"] = Path(
        model_path or os.environ.get("FLIGHT_MODEL_PATH", DEFAULT_MODEL_PATH)
    )

    if app.config["MODEL"] is None and app.config["MODEL_PATH"].is_file():
        app.config["MODEL"] = joblib.load(app.config["MODEL_PATH"])

    @app.get("/healthz")
    def healthcheck():
        if app.config["MODEL"] is None:
            return jsonify({"status": "not_ready", "error": "Model artifact is unavailable."}), 503
        return jsonify({"status": "ok"})

    @app.post("/predict")
    def predict():
        if app.config["MODEL"] is None:
            return jsonify({"error": "Model artifact is unavailable."}), 503

        payload, error = _validate_payload(request.get_json(silent=True))
        if error:
            return jsonify({"error": error}), 400
        category_error = _validate_trained_categories(app.config["MODEL"], payload)
        if category_error:
            return jsonify({"error": category_error}), 400

        features = pd.DataFrame([payload])
        prediction = float(app.config["MODEL"].predict(features)[0])
        log_event(
            "Travel_Price_Prediction",
            "flight_api_prediction",
            params={
                "departure": payload["from"],
                "arrival": payload["to"],
                "flight_type": payload["flightType"],
                "agency": payload["agency"],
                "flight_time_hours": payload["time"],
                "distance_km": payload["distance"],
            },
            metrics={"predicted_price": prediction},
            tags={"component": "flight-price", "event_type": "prediction", "source": "rest-api"},
        )
        return jsonify({"predicted_price": round(prediction, 2)})

    return app


app = create_app()

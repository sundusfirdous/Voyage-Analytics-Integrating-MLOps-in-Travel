from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from flight_price_regression.api import create_app


class ConstantModel:
    named_steps = {
        "preprocessing": SimpleNamespace(
            named_transformers_={
                "categorical": SimpleNamespace(
                    categories_=[
                        ["Boston"],
                        ["Chicago"],
                        ["economy"],
                        ["North"],
                    ]
                )
            }
        )
    }

    def predict(self, features: pd.DataFrame) -> list[float]:
        assert list(features.columns) == [
            "from",
            "to",
            "flightType",
            "agency",
            "time",
            "distance",
        ]
        return [123.456]


def valid_payload() -> dict[str, object]:
    return {
        "from": "Boston",
        "to": "Chicago",
        "flightType": "economy",
        "agency": "North",
        "time": 2.5,
        "distance": 1000,
    }


def test_predict_returns_price_and_logs_event():
    client = create_app(model=ConstantModel()).test_client()

    with patch("flight_price_regression.api.log_event") as log_event:
        response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.get_json() == {"predicted_price": 123.46}
    log_event.assert_called_once()


def test_predict_rejects_missing_and_invalid_fields():
    client = create_app(model=ConstantModel()).test_client()

    missing_response = client.post("/predict", json={"from": "Boston"})
    invalid_response = client.post(
        "/predict",
        json={**valid_payload(), "distance": -1},
    )

    assert missing_response.status_code == 400
    assert "Missing required field" in missing_response.get_json()["error"]
    assert invalid_response.status_code == 400
    assert "distance" in invalid_response.get_json()["error"]


def test_predict_rejects_categories_not_seen_during_training():
    client = create_app(model=ConstantModel()).test_client()

    response = client.post(
        "/predict",
        json={**valid_payload(), "from": "Unknown City"},
    )

    assert response.status_code == 400
    assert "from" in response.get_json()["error"]


def test_healthcheck_is_not_ready_without_model(tmp_path):
    client = create_app(model_path=tmp_path / "missing.joblib").test_client()

    response = client.get("/healthz")

    assert response.status_code == 503
    assert response.get_json()["status"] == "not_ready"

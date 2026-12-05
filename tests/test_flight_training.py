import pandas as pd
import pytest

from flight_price_regression.train_model import (
    FEATURE_COLUMNS,
    fit_and_evaluate,
    prepare_training_data,
)


def sample_flights() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "from": "A",
                "to": "B",
                "flightType": "economy",
                "agency": "North",
                "time": 2.0 + index / 10,
                "distance": 100.0 + index,
                "price": 100.0 + index * 2,
            }
            for index in range(30)
        ]
    )


def test_prepare_training_data_drops_invalid_rows_and_keeps_model_features():
    source = sample_flights()
    source.loc[0, "price"] = -1

    prepared = prepare_training_data(source)

    assert len(prepared) == 29
    assert list(prepared.loc[:, FEATURE_COLUMNS].columns) == list(FEATURE_COLUMNS)


def test_prepare_training_data_reports_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_training_data(pd.DataFrame({"price": [100]}))


def test_fit_and_evaluate_returns_finite_holdout_metrics():
    model, metrics, training_records = fit_and_evaluate(sample_flights(), n_estimators=5)

    assert training_records == 30
    assert set(metrics) == {"mse", "rmse", "mae", "r2"}
    assert all(pd.notna(value) for value in metrics.values())
    assert len(model.predict(sample_flights().loc[:, FEATURE_COLUMNS])) == 30

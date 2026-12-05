import pandas as pd
import pytest

from hotel_reccomendation_system.recommender import (
    evaluate_temporal_holdout,
    recommend_hotels,
)


def test_profile_uses_history_to_rank_matching_destination_and_preferences():
    hotels = pd.DataFrame(
        [
            {"hotelName": "Visited", "place": "Rome", "price": 100, "days": 2},
            {"hotelName": "Good fit", "place": "Rome", "price": 105, "days": 2},
            {"hotelName": "Poor fit", "place": "Rome", "price": 500, "days": 8},
            {"hotelName": "Other city", "place": "Paris", "price": 105, "days": 2},
        ]
    )
    history = pd.DataFrame(
        [
            {
                "userCode": 7,
                "hotelName": "Visited",
                "place": "Rome",
                "price": 100,
                "days": 2,
            }
        ]
    )

    recommendations = recommend_hotels(hotels, history, user_code="7", limit=3)

    assert recommendations.iloc[0]["hotelName"] == "Visited"
    assert set(recommendations["place"]) == {"Rome"}


def test_profile_lookup_fails_explicitly_when_history_is_missing():
    hotels = pd.DataFrame(
        [{"hotelName": "A", "place": "Rome", "price": 100, "days": 2}]
    )
    history = pd.DataFrame(
        columns=["userCode", "hotelName", "place", "price", "days"]
    )

    with pytest.raises(ValueError, match="No hotel history"):
        recommend_hotels(hotels, history, user_code="unknown")


def test_temporal_holdout_reports_recommendation_metrics():
    hotels = pd.DataFrame(
        [
            {"hotelName": "First", "place": "Rome", "price": 100, "days": 2},
            {"hotelName": "Held out", "place": "Rome", "price": 105, "days": 2},
        ]
    )
    history = pd.DataFrame(
        [
            {
                "userCode": 7,
                "hotelName": "First",
                "place": "Rome",
                "price": 100,
                "days": 2,
                "date": "2024-01-01",
            },
            {
                "userCode": 7,
                "hotelName": "Held out",
                "place": "Rome",
                "price": 105,
                "days": 2,
                "date": "2024-02-01",
            },
        ]
    )

    metrics = evaluate_temporal_holdout(hotels, history, k=2)

    assert metrics == {
        "evaluated_users": 1,
        "k": 2,
        "hit_rate_at_k": 1.0,
        "precision_at_k": 0.5,
    }

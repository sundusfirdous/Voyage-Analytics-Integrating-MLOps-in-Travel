import pandas as pd


HOTEL_COLUMNS = ("hotelName", "place", "price", "days")
HISTORY_COLUMNS = ("userCode", "hotelName", "place", "price", "days")


def recommend_hotels(
    hotels: pd.DataFrame,
    history: pd.DataFrame,
    *,
    user_code: str | None = None,
    place: str | None = None,
    price_range: tuple[float, float] | None = None,
    days_range: tuple[float, float] | None = None,
    limit: int = 10,
) -> pd.DataFrame:
    missing_hotel_columns = set(HOTEL_COLUMNS) - set(hotels.columns)
    if missing_hotel_columns:
        missing = ", ".join(sorted(missing_hotel_columns))
        raise ValueError(f"Hotel data is missing required columns: {missing}.")
    missing_history_columns = set(HISTORY_COLUMNS) - set(history.columns)
    if missing_history_columns:
        missing = ", ".join(sorted(missing_history_columns))
        raise ValueError(f"Hotel history is missing required columns: {missing}.")
    if limit < 1:
        raise ValueError("Recommendation limit must be at least one.")

    candidates = hotels.loc[:, HOTEL_COLUMNS].copy()
    candidates["price"] = pd.to_numeric(candidates["price"], errors="coerce")
    candidates["days"] = pd.to_numeric(candidates["days"], errors="coerce")
    candidates["place"] = candidates["place"].astype("string").str.strip()
    candidates = candidates.dropna(subset=list(HOTEL_COLUMNS))

    history_columns = list(HISTORY_COLUMNS)
    if "date" in history.columns:
        history_columns.append("date")
    cleaned_history = history.loc[:, history_columns].copy()
    cleaned_history["userCode"] = cleaned_history["userCode"].astype("string").str.strip()
    cleaned_history["hotelName"] = cleaned_history["hotelName"].astype("string").str.strip()
    cleaned_history["place"] = cleaned_history["place"].astype("string").str.strip()
    cleaned_history["price"] = pd.to_numeric(cleaned_history["price"], errors="coerce")
    cleaned_history["days"] = pd.to_numeric(cleaned_history["days"], errors="coerce")
    cleaned_history = cleaned_history.dropna(subset=list(HISTORY_COLUMNS))

    profile = cleaned_history.iloc[0:0]
    if user_code is not None:
        profile = cleaned_history.loc[cleaned_history["userCode"].eq(str(user_code))]
        if profile.empty:
            raise ValueError(f"No hotel history found for user '{user_code}'.")

        if place is None:
            if "date" in profile.columns:
                dated_profile = profile.assign(
                    _date=pd.to_datetime(profile["date"], errors="coerce")
                ).dropna(subset=["_date"])
            else:
                dated_profile = profile.iloc[0:0]
            if dated_profile.empty:
                place = str(profile["place"].mode().iloc[0])
            else:
                place = str(
                    dated_profile.sort_values("_date", kind="mergesort").iloc[-1]["place"]
                )

    if place is not None:
        candidates = candidates.loc[candidates["place"].eq(place)]
    if price_range is not None:
        candidates = candidates.loc[candidates["price"].between(*price_range)]
    if days_range is not None:
        candidates = candidates.loc[candidates["days"].between(*days_range)]

    if candidates.empty:
        return candidates.reset_index(drop=True)

    popularity = cleaned_history.groupby("hotelName").size()
    candidates["_popularity"] = (
        candidates["hotelName"].map(popularity).fillna(0).astype(int)
    )
    if user_code is not None:
        preferred_price = float(profile["price"].median())
        preferred_days = float(profile["days"].median())
        candidates["_preference_distance"] = (
            (candidates["price"] - preferred_price).abs() / max(preferred_price, 1)
            + (candidates["days"] - preferred_days).abs() / max(preferred_days, 1)
        )
        candidates = candidates.sort_values(
            ["_preference_distance", "_popularity", "price"],
            ascending=[True, False, True],
        )
    else:
        candidates = candidates.sort_values(
            ["_popularity", "price"],
            ascending=[False, True],
        )

    return candidates.loc[:, HOTEL_COLUMNS].head(limit).reset_index(drop=True)


def evaluate_temporal_holdout(
    hotels: pd.DataFrame,
    history: pd.DataFrame,
    *,
    k: int = 5,
) -> dict[str, float | int]:
    if "date" not in history.columns:
        raise ValueError("Hotel history requires a date column for temporal evaluation.")
    if k < 1:
        raise ValueError("Evaluation cutoff k must be at least one.")

    dated_history = history.copy()
    dated_history["_evaluation_date"] = pd.to_datetime(
        dated_history["date"], errors="coerce"
    )
    dated_history = dated_history.dropna(
        subset=["userCode", "hotelName", "place", "_evaluation_date"]
    )

    hits = 0
    evaluated_users = 0
    recommended_slots = 0
    for user_code, user_history in dated_history.groupby("userCode", sort=False):
        ordered_history = user_history.sort_values(
            "_evaluation_date", kind="mergesort"
        )
        if len(ordered_history) < 2:
            continue

        training_history = ordered_history.iloc[:-1]
        held_out_hotel = str(ordered_history.iloc[-1]["hotelName"])
        recommendations = recommend_hotels(
            hotels,
            training_history,
            user_code=str(user_code),
            limit=k,
        )
        evaluated_users += 1
        recommended_slots += min(k, len(recommendations))
        if recommendations["hotelName"].astype(str).eq(held_out_hotel).any():
            hits += 1

    if evaluated_users == 0 or recommended_slots == 0:
        raise ValueError("No users have enough dated history for temporal evaluation.")

    return {
        "evaluated_users": evaluated_users,
        "k": k,
        "hit_rate_at_k": hits / evaluated_users,
        "precision_at_k": hits / recommended_slots,
    }

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from mlrun.mlflow_tracking import log_event
from hotel_reccomendation_system.recommender import recommend_hotels

IMAGE_PATH = APP_DIR / "hotel_room.jpg"
DATA_PATHS = (
    APP_DIR / "hotel_features.csv",
    PROJECT_DIR / "hotel_features.csv",
    PROJECT_DIR / "data" / "hotel_features.csv",
)
HISTORY_PATH = PROJECT_DIR / "data" / "users_hotel_history.csv"
REQUIRED_COLUMNS = {"hotelName", "place", "price", "days"}

st.set_page_config(page_title="Hotel recommendations", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-image: url('https://images.unsplash.com/photo-1631049307264-da0ec9d70304?w=1200');
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data() -> pd.DataFrame:
    for path in DATA_PATHS:
        if path.is_file():
            return pd.read_csv(path)
    return pd.DataFrame()


st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", ["Hotel recommendations"])
if section != "Hotel recommendations":
    st.stop()

st.title("Hotel Recommendation System")
st.markdown("Find hotels based on destination, price, and length of stay.")

hotel_features = load_data()

if hotel_features.empty:
    st.info(
        "Hotel data is not available. Add hotel_features.csv beside hotelapp.py "
        "or in the project's data folder."
    )
else:
    missing_columns = REQUIRED_COLUMNS - set(hotel_features.columns)
    if missing_columns:
        st.error(
            "hotel_features.csv is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    else:
        hotels = hotel_features.copy()
        for column in ("price", "days"):
            hotels[column] = pd.to_numeric(hotels[column], errors="coerce")

        invalid_rows = hotels[list(REQUIRED_COLUMNS)].isna().any(axis=1)
        if invalid_rows.any():
            st.warning(f"Skipping {int(invalid_rows.sum())} rows with missing or invalid values.")
            hotels = hotels.loc[~invalid_rows].copy()

        hotels["place"] = hotels["place"].astype(str).str.strip()
        hotels = hotels.loc[hotels["place"].ne("")]

        if hotels.empty:
            st.info("There are no valid hotel rows to recommend.")
        else:
            place = st.selectbox("**Select a place**", sorted(hotels["place"].unique()))
            history = (
                pd.read_csv(HISTORY_PATH)
                if HISTORY_PATH.is_file()
                else pd.DataFrame(columns=["userCode", "hotelName", "place", "price", "days"])
            )
            profile_ids = (
                sorted(history["userCode"].dropna().astype(str).unique())
                if "userCode" in history.columns
                else []
            )
            selected_profile = st.selectbox(
                "Optional traveler profile",
                ["Guest", *profile_ids],
            )

            price_min = float(hotels["price"].min())
            price_max = float(hotels["price"].max())
            days_min = float(hotels["days"].min())
            days_max = float(hotels["days"].max())

            if price_min == price_max:
                price_range = (price_min, price_max)
                st.caption(f"Available price: {price_min:g}")
            else:
                price_range = st.slider(
                    "**Price range**",
                    min_value=price_min,
                    max_value=price_max,
                    value=(price_min, price_max),
                )

            if days_min == days_max:
                days_range = (days_min, days_max)
                st.caption(f"Available stay duration: {days_min:g} days")
            else:
                days_range = st.slider(
                    "**Stay duration (days)**",
                    min_value=days_min,
                    max_value=days_max,
                    value=(days_min, days_max),
                )

            if st.button("Get recommendations", type="primary"):
                recommendations = recommend_hotels(
                    hotels,
                    history,
                    user_code=None if selected_profile == "Guest" else selected_profile,
                    place=place,
                    price_range=price_range,
                    days_range=days_range,
                )
                log_event(
                    "Hotel_Recommendations",
                    "hotel_recommendation",
                    params={
                        "place": str(place),
                        "price_min": float(price_range[0]),
                        "price_max": float(price_range[1]),
                        "days_min": float(days_range[0]),
                        "days_max": float(days_range[1]),
                        "personalized": selected_profile != "Guest",
                    },
                    metrics={"recommendation_count": float(len(recommendations))},
                    tags={
                        "component": "hotel-recommendation",
                        "event_type": "recommendation",
                        "result": "found" if not recommendations.empty else "empty",
                    },
                )
                if recommendations.empty:
                    st.info("No hotels match the selected preferences.")
                else:
                    st.subheader("Recommended hotels")
                    st.dataframe(
                        recommendations,
                        hide_index=True,
                        width="stretch",
                        alt="Hotels matching the selected place, price, and stay duration",
                    )
                    st.subheader("Daily price comparison")
                    st.bar_chart(
                        recommendations.set_index("hotelName")[["price"]]
                    )

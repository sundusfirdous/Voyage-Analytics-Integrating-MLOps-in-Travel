from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from mlrun.mlflow_tracking import log_event


MODEL_PATH = APP_DIR / "flight_price_model_pipeline.joblib"
DATA_PATH = PROJECT_DIR / "data" / "flights.csv"

st.set_page_config(page_title="Flight Price Predictor", layout="centered")
st.title("Flight Price Predictor")

if not MODEL_PATH.is_file():
    st.error(
        "The trained flight model was not found. Run "
        "`python -m flight_price_regression.train_model` from the project root."
    )
    st.stop()

if not DATA_PATH.is_file():
    st.error(f"Flight route data was not found at `{DATA_PATH}`.")
    st.stop()

model = joblib.load(MODEL_PATH)
flight_data = pd.read_csv(DATA_PATH)

st.write("Enter the route and fare details to estimate the price per passenger.")
from_location = st.selectbox("Departure location", sorted(flight_data["from"].unique()))
arrival_options = sorted(
    flight_data.loc[flight_data["from"].eq(from_location), "to"].unique()
)
to_location = st.selectbox("Arrival location", arrival_options)

route_data = flight_data.loc[
    flight_data["from"].eq(from_location) & flight_data["to"].eq(to_location)
]
route_row = route_data.iloc[0]
st.caption(
    f"Typical route data: {float(route_row['time']):g} hours, "
    f"{float(route_row['distance']):g} km."
)

flight_type = st.selectbox("Flight type", sorted(flight_data["flightType"].unique()))
agency = st.selectbox("Agency", sorted(flight_data["agency"].unique()))
passengers = st.number_input("Passengers", min_value=1, value=1, step=1)

if st.button("Predict price", type="primary"):
    features = pd.DataFrame(
        [
            {
                "from": from_location,
                "to": to_location,
                "flightType": flight_type,
                "agency": agency,
                "time": float(route_row["time"]),
                "distance": float(route_row["distance"]),
            }
        ]
    )
    predicted_price = float(model.predict(features)[0])
    total_price = predicted_price * passengers

    log_event(
        "Travel_Price_Prediction",
        "flight_streamlit_prediction",
        params={
            "departure": str(from_location),
            "arrival": str(to_location),
            "flight_type": str(flight_type),
            "agency": str(agency),
            "passengers": int(passengers),
            "flight_time_hours": float(route_row["time"]),
            "distance_km": float(route_row["distance"]),
        },
        metrics={
            "predicted_price_per_passenger": predicted_price,
            "estimated_total_price": total_price,
        },
        tags={"component": "flight-price", "event_type": "prediction"},
    )
    st.success(f"Estimated total: R$ {total_price:,.2f}")

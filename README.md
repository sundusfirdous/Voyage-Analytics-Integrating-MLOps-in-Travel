# Voyage analytics for the travel industry

This repository demonstrates regression, classification, recommendation, model tracking, API serving, containerization, orchestration, and deployment using travel datasets.

## Project layout

```text
.
├── airflow/
│   ├── dags/
│   │   └── flight_price_training.py
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   ├── flights.csv
│   ├── hotel_features.csv
│   ├── hotels.csv
│   ├── users.csv
│   └── users_hotel_history.csv
├── docs/
│   └── mlops_workflows.md
├── flight_price_regression/
│   ├── __init__.py
│   ├── api.py
│   ├── app.py
│   ├── flight_price_model_pipeline.joblib
│   ├── flight_price_model_rf.joblib
│   ├── le_agency.joblib
│   ├── le_from.joblib
│   ├── le_to.joblib
│   ├── le_type.joblib
│   ├── new_df.csv
│   └── train_model.py
├── gender_classification_files/
│   ├── classifier.pkl
│   ├── genderapp.py
│   ├── label_encoder.pkl
│   ├── name_gender_classifier.pkl
│   ├── pca.pkl
│   └── train_gender_classifier.py
├── hotel_reccomendation_system/
│   ├── hotel_room.jpg
│   ├── hotelapp.py
│   └── recommender.py
├── k8s/
│   └── flight-price-api.yaml
├── mlrun/
│   ├── archive/
│   │   └── mlflow_legacy.db
│   ├── __init__.py
│   ├── mlflow_tracking.py
│   └── model_comparison.csv
├── tests/
│   ├── test_flight_api.py
│   ├── test_flight_training.py
│   └── test_hotel_recommender.py
├── .dockerignore
├── .gitignore
├── Capstone_Project_Productionization_of_ML_Systems.ipynb
├── docker-compose.yml
├── Dockerfile
├── Jenkinsfile
├── README.md
├── requirements-api.txt
├── requirements-dev.txt
└── requirements.txt
```

## Environment setup

Python 3.12 is the recommended local runtime. Create a virtual environment and install the project dependencies from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For running the focused test suite:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The sentence-transformer model used by the gender classifier downloads on first use and needs internet access at that time.

## Models and applications

### Flight-price regression

Train the pipeline from `data/flights.csv`. Training validates the input, uses a held-out test split, saves the fitted preprocessing/model pipeline, and logs parameters, holdout metrics, and the model artifact to MLflow:

```powershell
python -m flight_price_regression.train_model
```

The artifact is saved as `flight_price_regression/flight_price_model_pipeline.joblib`. Run the interactive Streamlit predictor:

```powershell
streamlit run flight_price_regression\app.py
```

The Flask API accepts `POST /predict` with this JSON shape:

```json
{
  "from": "Recife (PE)",
  "to": "Florianopolis (SC)",
  "flightType": "firstClass",
  "agency": "FlyingDrops",
  "time": 1.76,
  "distance": 676.53
}
```

Run the API locally after training:

```powershell
python -m flask --app flight_price_regression.api run --host 127.0.0.1 --port 5000
```

It exposes `GET /healthz` and `POST /predict`. Predictions and their non-identifying input parameters are logged to the `Travel_Price_Prediction` MLflow experiment.

### Gender classification

Use the Streamlit training page to build and log a model bundle from `data/users.csv`, then run the prediction app:

```powershell
streamlit run gender_classification_files\train_gender_classifier.py
streamlit run gender_classification_files\genderapp.py
```

The training data must include `name` and `gender`, and all three supported labels: `male`, `female`, and `none`.
The prediction page accepts a name, predicts gender from that name, and looks up matching CSV records to display their user code, company, gender, and age. If multiple records share the name, all matches are shown.

### Hotel recommendations

```powershell
streamlit run hotel_reccomendation_system\hotelapp.py
```

The app filters candidate hotels by destination, price, and duration. Selecting a traveler profile personalizes ranking from historical destination, price, stay-length, and hotel popularity. Without a profile, recommendations use historical popularity and price.

## MLflow tracking

The default local tracking database is `mlrun/mlflow.db`. Each successful flight training run logs its metrics and model artifact, then creates a new version of the `FlightPriceRegressor` registered model. Start the UI from the repository root:

```powershell
mlflow server --backend-store-uri "sqlite:///mlrun/mlflow.db" --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000`. The flight training run is named `flight_price_random_forest`; compare runs in `Travel_Price_Prediction` and inspect versions under `FlightPriceRegressor`. The API and Streamlit apps log prediction/recommendation events. In Docker Compose and Kubernetes, the tracking URI points to the MLflow service.

## Docker Compose

Train the flight model first, then build and start the API, MLflow, and local Airflow services:

```powershell
docker compose up --build
```

- Flight API: `http://127.0.0.1:8080`
- MLflow UI: `http://127.0.0.1:5001`
- Airflow UI: `http://127.0.0.1:8081`

Airflow runs in its local standalone mode for this demonstration. Trigger or enable the `flight_price_model_retraining` DAG in the Airflow UI. It retrains weekly by default and logs the new model to MLflow. The model file is written into the mounted project folder; rebuild the API image to package a newly trained model.

## Kubernetes

The manifests in `k8s/flight-price-api.yaml` define the `travel-mlops` namespace, persistent MLflow storage, MLflow service, flight API deployment, and API service. Build the image first:

```powershell
docker build --target api -t voyage-flight-api:latest .
kubectl apply -f k8s\flight-price-api.yaml
kubectl get pods -n travel-mlops
kubectl port-forward service/flight-price-api 8080:5000 -n travel-mlops
```

The image must be available to the Kubernetes cluster. For remote clusters, push it to a registry and update the manifest image reference before applying it. The included SQLite-backed MLflow deployment and single-volume claim are for a small demonstration; use a managed metadata database and object storage for production.

## Jenkins CI/CD

`Jenkinsfile` installs test dependencies, runs tests, trains and tracks the model, builds the API image, and on the `main` branch publishes and deploys it. Configure a Jenkins agent with Python, Docker, and `kubectl`; add a username/password credential named `docker-registry`, a file credential named `kubeconfig`, and a `DOCKER_REGISTRY` environment value containing the registry host/namespace. The Kubernetes cluster must be able to pull the published image.

## Notebook and workflow guide

The project-template notebook is at the repository root: `Capstone_Project_Productionization_of_ML_Systems.ipynb`. Workflow steps and screenshot capture points are in [docs/mlops_workflows.md](docs/mlops_workflows.md).

The presentation video and external Google Drive sharing/submission are intentionally left to the project author.

## Data notes

- Flight modeling uses `data/flights.csv` and excludes booking/user identifiers and dates from model features.
- Gender modeling uses names and gender labels from `data/users.csv`.
- Candidate hotels come from `data/hotel_features.csv`; historical preferences come from `data/users_hotel_history.csv`.
- The recommender is a transparent history-based baseline, not a trained neural recommender.

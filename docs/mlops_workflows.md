# MLOps workflow and evidence guide

This document records the project workflow and the screenshots to capture for the written submission. It assumes the required tools and project environment are already available; it intentionally does not include tool installation steps.

## 1. Flight-price REST API

1. Train the model with `python -m flight_price_regression.train_model`.
2. Start the API with `python -m flask --app flight_price_regression.api run --host 127.0.0.1 --port 5000`.
3. Check `http://127.0.0.1:5000/healthz`.
4. Send a `POST` to `http://127.0.0.1:5000/predict` with:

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

5. Confirm the response contains `predicted_price`; invalid or missing values should return HTTP 400.

**Screenshot to add:** Successful API request and JSON response; optionally capture the health endpoint separately.

## 2. Streamlit application

Start the flight predictor with `streamlit run flight_price_regression\app.py`. It requires the trained artifact and reads route details from `data/flights.csv`.

The gender workflow uses `streamlit run gender_classification_files\train_gender_classifier.py`, then `streamlit run gender_classification_files\genderapp.py`. The hotel app is started with `streamlit run hotel_reccomendation_system\hotelapp.py`.

The gender prediction page accepts a name, predicts gender from that name, and displays matching records from the users CSV, including user code, company, gender, and age. If multiple records share the name, all matches are shown.

**Screenshots to add:** Flight prediction form/result, gender training/evaluation result and prediction, and a hotel recommendation with a traveler profile selected. Avoid including raw names or unnecessary user identifiers in screenshots.

## 3. Docker deployment

Train the flight model before building the image:

```powershell
python -m flight_price_regression.train_model
docker build --target api -t voyage-flight-api:latest .
docker run --rm -p 8080:5000 voyage-flight-api:latest
```

The container exposes `/healthz` and `/predict`. For integrated local services, `docker compose up --build` starts the API, MLflow, and Airflow; open the API on port 8080, MLflow on 5001, and Airflow on 8081.

**Screenshot to add:** Successful image build and running container with the API health response.

## 4. Kubernetes deployment

Make the `voyage-flight-api:latest` image available to the selected cluster, then apply the manifests:

```powershell
kubectl apply -f k8s\flight-price-api.yaml
kubectl get pods -n travel-mlops
kubectl port-forward service/flight-price-api 8080:5000 -n travel-mlops
```

The manifest creates the namespace, MLflow service/storage, and flight API deployment/service. Use a registry image reference for remote clusters.

**Screenshots to add:** Kubernetes pods/services in the `travel-mlops` namespace and a successful API health response through port-forwarding.

## 5. Airflow scheduling

With the Compose services running, open `http://127.0.0.1:8081`, sign in using the credentials shown by the Airflow standalone service, and locate `flight_price_model_retraining`. Enable it or trigger it manually. The DAG runs weekly and calls the repository training script; it writes the model artifact to the mounted project directory and logs the run to MLflow.

**Screenshots to add:** DAG overview, successful task graph, and task log showing the training result. Do not include passwords or secrets.

## 6. Jenkins CI/CD

The root `Jenkinsfile` runs tests, retrains the model, builds the API image, and publishes/deploys on the `main` branch. Configure Jenkins with:

- A username/password credential named `docker-registry`.
- A file credential named `kubeconfig`.
- `DOCKER_REGISTRY` set to the destination registry host/namespace.
- A multibranch pipeline that builds the `main` branch.

After a successful run, Jenkins updates the Kubernetes deployment image and waits for rollout completion.

**Screenshots to add:** Successful Jenkins stages for tests, training, image build, publish, and Kubernetes rollout. Hide credential values.

## 7. MLflow experiment tracking

Open the configured MLflow UI (`http://127.0.0.1:5001` for Compose or the configured local server). Inspect the `Travel_Price_Prediction` experiment:

- `flight_price_random_forest` records training parameters, holdout MSE/RMSE/MAE/R-squared, and both the sklearn model and joblib bundle artifacts.
- Each successful training run registers a new `FlightPriceRegressor` model version; inspect the run history before selecting a version for release.
- API and Streamlit prediction actions log their parameters and prediction metrics.
- The hotel app logs recommendation filters and result counts.

**Screenshots to add:** Experiment/run list, a run's parameter and metric panels, and its model artifact listing.

## 8. Model evaluation and limitations

The flight trainer holds out 20% of valid records with a fixed seed and reports MSE, RMSE, MAE, and R-squared. The gender notebook reports held-out accuracy and per-class precision/recall. The hotel recommender is a history-based ranking baseline; its quality should be evaluated with a chronological holdout before being described as a production recommender.

On the current bundled data, the flight holdout run achieved RMSE 2.18 and R-squared 0.99996. The hotel recommender's temporal holdout over 1,288 users achieved hit rate@5 0.172 and precision@5 0.043. Treat these as dataset-specific baselines, not guarantees of production performance.

For a production deployment, replace the demonstration SQLite MLflow store with managed metadata/object storage, configure registry and access controls, and establish monitored retraining/rollback policies.

## Presentation

The project video is intentionally excluded from this repository deliverable and will be created by the project author.

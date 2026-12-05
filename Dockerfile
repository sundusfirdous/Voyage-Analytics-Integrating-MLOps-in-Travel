FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir -r requirements-api.txt

FROM base AS mlflow
RUN mkdir -p /mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--backend-store-uri", "sqlite:////mlflow/mlflow.db", "--default-artifact-root", "/mlflow/artifacts", "--host", "0.0.0.0", "--port", "5000"]

FROM base AS api
COPY flight_price_regression ./flight_price_regression
COPY mlrun ./mlrun
ENV FLIGHT_MODEL_PATH=/app/flight_price_regression/flight_price_model_pipeline.joblib
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/healthz', timeout=3)"
CMD ["gunicorn", "--workers", "2", "--bind", "0.0.0.0:5000", "flight_price_regression.api:app"]
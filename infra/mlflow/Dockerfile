FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir "mlflow>=2.19.0,<3.0.0" "sqlalchemy>=2.0.0,<2.1.0" "psycopg2-binary>=2.9.9" \
    && mkdir -p /mlflow/artifacts

EXPOSE 5000

CMD ["sh", "-c", "mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri \"${MLFLOW_BACKEND_STORE_URI}\" --serve-artifacts --artifacts-destination /mlflow/artifacts"]

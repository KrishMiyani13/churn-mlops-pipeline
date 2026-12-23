FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY sql ./sql
ENV PYTHONPATH=/app/src MODEL_DIR=/app/models
# Train at build time so the image is self-contained (for production, pull a versioned model
# artifact from S3/GCS or a model registry instead and keep training in its own job).
RUN python -m churn.pipeline --db /tmp/telecom.db --out /app/models --rows 20000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn churn.api:app --host 0.0.0.0 --port ${PORT:-8000}"]

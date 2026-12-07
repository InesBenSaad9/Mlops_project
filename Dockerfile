
FROM python:3.11-slim

WORKDIR /app

# Install API and MLflow dependencies
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Copy the FastAPI application
COPY app.py .

# Copy the trained MLflow model
COPY mlflow_model/ ./mlflow_model/

# Expose API port
EXPOSE 8000

# Launch FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]


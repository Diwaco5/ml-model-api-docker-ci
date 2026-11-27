# FastAPI ML Inference Service

A containerized machine learning inference microservice built with **FastAPI**, **Scikit-Learn**, **Docker**, **Pytest**, and **GitHub Actions CI**.

## Features
- **FastAPI & Pydantic Validation:** Strongly typed request schemas with automatic `422` validation and custom `400` input shape checks.
- **Startup Model Lifecycle:** Loads the serialized Scikit-Learn model (`model.joblib`) once at startup using FastAPI's `lifespan` context manager.
- **Reusable API Key Authentication:** Protects inference routes via a modular `Depends(verify_api_key)` header check (`x-api-key`).
- **Single & Batch Inference:** Supports both single-record predictions (`POST /predict`) and vectorized batch scoring (`POST /predict-batch`).
- **Health Monitoring:** Exposes a public `GET /health` readiness endpoint to verify service and model availability.
- **Automated CI Pipeline:** Runs `pytest` unit/integration tests and validates the `Dockerfile` build on every push and pull request via GitHub Actions.

## Project Structure
```text
fastapi-ml-inference-service/
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI workflow (pytest + Docker build)
├── .dockerignore           # Excludes cache and temporary files from Docker image
├── Dockerfile              # Container definition (python:3.11-slim)
├── main.py                 # FastAPI application, endpoints, and lifespan loader
├── model.joblib            # Serialized Scikit-Learn LinearRegression artifact
├── README.md               # Project documentation
├── requirements.txt        # Runtime Python dependencies
└── test_main.py            # Automated pytest suite using FastAPI TestClient
```

## Quickstart (Local Python)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   pip install pytest httpx
   ```

2. **Run the automated test suite:**
   ```bash
   pytest -v
   ```

3. **Start the API server:**
   ```bash
   uvicorn main:app --reload
   ```
   Interactive Swagger documentation is available at `http://127.0.0`.

## Quickstart (Docker)

1. **Build the Docker image:**
   ```bash
   docker build -t fastapi-ml-inference-service:v1 .
   ```

2. **Run the container:**
   ```bash
   docker run -d -p 8000:8000 --name ml-api fastapi-ml-inference-service:v1
   ```

## Example API Requests

### Health Check (`GET /health`)
```bash
curl http://127.0.0
```
**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### Single Prediction (`POST /predict`)
```bash
curl -X POST http://127.0.0 \
  -H "Content-Type: application/json" \
  -H "x-api-key: secret-key-123" \
  -d '{"features": [5.0, 6.0, 7.0], "model_version": "v1"}'
```
**Response:**
```json
{
  "prediction": 38.0,
  "model_version": "v1"
}
```

### Batch Prediction (`POST /predict-batch`)
```bash
curl -X POST http://127.0.0-batch \
  -H "Content-Type: application/json" \
  -H "x-api-key: secret-key-123" \
  -d '{
    "instances": [
      [1.0, 2.0, 3.0],
      [5.0, 6.0, 7.0]
    ],
    "model_version": "v1"
  }'
```
**Response:**
```json
{
  "predictions": [14.0, 38.0],
  "count": 2,
  "model_version": "v1"
}
```

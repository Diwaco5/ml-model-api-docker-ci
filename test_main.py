import pytest
from fastapi.testclient import TestClient
from main import app

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}

def test_predict_success(client):
    response = client.post(
        "/predict",
        headers={"x-api-key": "secret-key-123"},
        json={"features": [5.0, 6.0, 7.0]}
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == 38.0

def test_predict_invalid_api_key(client):
    response = client.post(
        "/predict",
        headers={"x-api-key": "wrong-key"},
        json={"features": [5.0, 6.0, 7.0]}
    )
    assert response.status_code == 401

def test_predict_wrong_feature_count(client):
    response = client.post(
        "/predict",
        headers={"x-api-key": "secret-key-123"},
        json={"features": [5.0, 6.0]}
    )
    assert response.status_code == 400

def test_predict_batch_success(client):
    response = client.post(
        "/predict-batch",
        headers={"x-api-key": "secret-key-123"},
        json={
            "instances": [
                [1.0, 2.0, 3.0],  # 1*1 + 2*2 + 3*3 = 14.0
                [5.0, 6.0, 7.0]   # 1*5 + 2*6 + 3*7 = 38.0
            ]
        }
    )
    assert response.status_code == 200
    assert response.json() == {
        "predictions": [14.0, 38.0],
        "count": 2,
        "model_version": "v1"
    }

def test_predict_batch_empty(client):
    response = client.post(
        "/predict-batch",
        headers={"x-api-key": "secret-key-123"},
        json={"instances": []}
    )
    assert response.status_code == 400

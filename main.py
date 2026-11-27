from contextlib import asynccontextmanager
import joblib
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

API_KEY = "secret-key-123"
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["regressor"] = joblib.load("model.joblib")
    yield
    ml_models.clear()

app = FastAPI(lifespan=lifespan)

def verify_api_key(x_api_key: str = Header(...)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return x_api_key

class PredictionInput(BaseModel):
    features: list[float]
    model_version: str = "v1"

class BatchPredictionInput(BaseModel):
    instances: list[list[float]]
    model_version: str = "v1"

@app.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "model_loaded": "regressor" in ml_models}

@app.post("/predict", dependencies=[Depends(verify_api_key)])
def predict(payload: PredictionInput) -> dict:
    if len(payload.features) != 3:
        raise HTTPException(status_code=400, detail="Expected exactly 3 features")
    
    features_2d = np.array([payload.features])
    pred = ml_models["regressor"].predict(features_2d)[0]
    
    return {
        "prediction": round(float(pred), 4),
        "model_version": payload.model_version
    }

@app.post("/predict-batch", dependencies=[Depends(verify_api_key)])
def predict_batch(payload: BatchPredictionInput) -> dict:
    if len(payload.instances) == 0:
        raise HTTPException(status_code=400, detail="Batch cannot be empty")
    
    if any(len(row) != 3 for row in payload.instances):
        raise HTTPException(status_code=400, detail="Each instance must have exactly 3 features")
    
    # payload.instances is already a 2D list of lists -> shape (N, 3)
    features_matrix = np.array(payload.instances)
    preds = ml_models["regressor"].predict(features_matrix)
    
    return {
        "predictions": [round(float(p), 4) for p in preds],
        "count": len(preds),
        "model_version": payload.model_version
    }

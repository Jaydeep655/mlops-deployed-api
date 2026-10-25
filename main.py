"""
New Project #3 — Production-Style Model Deployment (FastAPI + Docker)
---------------------------------------------------------------------
Why add this: HR Analytics, COVID forecasting, and NutriAI all show modeling
skill but nothing shows you can *ship* a model as a real service — which is
exactly what remote ML/DS roles pay for. This wraps a trained model (reuses
the HR attrition model from project 01, or swap in any sklearn model) behind
a REST API with input validation, health checks, and a Dockerfile, so it's a
one-command deploy to Render/Railway/Fly.io/AWS — all with free tiers.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload
    # then open http://localhost:8000/docs for interactive Swagger UI

Docker:
    docker build -t attrition-api .
    docker run -p 8000:8000 attrition-api
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import os

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Serves the Random Forest model from the HR Analytics project as a REST endpoint.",
    version="1.0.0",
)

MODEL_PATH = "attrition_model.joblib"
_bundle = None


class EmployeeFeatures(BaseModel):
    Age: int = Field(..., ge=18, le=70, example=34)
    MonthlyIncome: int = Field(..., ge=0, example=5500)
    JobSatisfaction: int = Field(..., ge=1, le=4, example=3)
    YearsAtCompany: int = Field(..., ge=0, example=4)
    OverTime: str = Field(..., example="No")
    # Extend with the remaining columns your model was trained on


@app.on_event("startup")
def load_model():
    global _bundle
    if os.path.exists(MODEL_PATH):
        _bundle = joblib.load(MODEL_PATH)
    else:
        _bundle = None  # API still boots; /predict will 503 until the model is present


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.post("/predict")
def predict(features: EmployeeFeatures):
    if _bundle is None:
        raise HTTPException(status_code=503, detail="Model not loaded — see MODEL_PATH in main.py")

    model, encoders, columns = _bundle["model"], _bundle["encoders"], _bundle["columns"]
    row = {col: 0 for col in columns}
    payload = features.dict()
    for col, val in payload.items():
        if col in encoders:
            row[col] = encoders[col].transform([val])[0]
        elif col in row:
            row[col] = val

    X = pd.DataFrame([row])[columns]
    proba = model.predict_proba(X)[0, 1]

    return {
        "attrition_probability": round(float(proba), 4),
        "risk_level": "high" if proba > 0.5 else "low",
    }

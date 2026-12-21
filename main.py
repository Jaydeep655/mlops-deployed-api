"""Employee attrition prediction API (FastAPI + scikit-learn + Docker).

    uvicorn main:app --reload      # then open http://localhost:8000/docs
    docker build -t attrition-api . && docker run -p 8000:8000 attrition-api
"""
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

bundle = joblib.load(Path(__file__).parent / "attrition_model.joblib")

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Random Forest trained on the IBM HR Analytics dataset. Open **POST /predict**, "
                "click **Try it out**, then **Execute**.",
    version="1.1.0",
)


class EmployeeFeatures(BaseModel):
    """Five required fields; the rest fall back to a typical employee's values."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "Age": 34, "MonthlyIncome": 5500, "JobSatisfaction": 3, "YearsAtCompany": 4, "OverTime": "No"}})

    Age: int = Field(..., ge=18, le=70)
    MonthlyIncome: int = Field(..., ge=0)
    JobSatisfaction: int = Field(..., ge=1, le=4)
    YearsAtCompany: int = Field(..., ge=0, le=60)
    OverTime: Literal["Yes", "No"]
    BusinessTravel: Optional[Literal["Non-Travel", "Travel_Rarely", "Travel_Frequently"]] = None
    Department: Optional[Literal["Human Resources", "Research & Development", "Sales"]] = None
    MaritalStatus: Optional[Literal["Single", "Married", "Divorced"]] = None
    DistanceFromHome: Optional[int] = Field(None, ge=0, le=100)
    EnvironmentSatisfaction: Optional[int] = Field(None, ge=1, le=4)
    WorkLifeBalance: Optional[int] = Field(None, ge=1, le=4)
    StockOptionLevel: Optional[int] = Field(None, ge=0, le=3)
    TotalWorkingYears: Optional[int] = Field(None, ge=0, le=60)


class Prediction(BaseModel):
    attrition_probability: float
    risk_level: Literal["high", "low"]
    defaulted_fields: list[str] = Field(description="Model inputs you did not send, filled with typical values")


LANDING = (Path(__file__).parent / "landing.html").read_text(encoding="utf-8")
for name, value in {"{accuracy}": f"{bundle['metrics']['accuracy']:.1%}",
                    "{roc_auc}": f"{bundle['metrics']['roc_auc']:.3f}",
                    "{recall}": f"{bundle['metrics']['attrition_recall']:.1%}"}.items():
    LANDING = LANDING.replace(name, value)


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def root(request: Request):
    """A small page with a live prediction form; the API itself is documented at /docs."""
    return LANDING.replace("{base}", str(request.base_url).rstrip("/"))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info")
def model_info():
    return {"model": "RandomForestClassifier", "test_metrics": bundle["metrics"], "features": bundle["columns"]}


@app.post("/predict", response_model=Prediction)
def predict(features: EmployeeFeatures):
    given = features.model_dump(exclude_none=True)
    row = {**bundle["defaults"], **given}
    for col, encoder in bundle["encoders"].items():
        row[col] = encoder.transform([row[col]])[0]
    proba = float(bundle["model"].predict_proba(pd.DataFrame([row])[bundle["columns"]])[0, 1])
    return Prediction(
        attrition_probability=round(proba, 4),
        risk_level="high" if proba > 0.5 else "low",
        defaulted_fields=[c for c in bundle["columns"] if c not in given],
    )

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
EMPLOYEE = {"Age": 34, "MonthlyIncome": 5500, "JobSatisfaction": 3, "YearsAtCompany": 4, "OverTime": "No"}


def predict(**changes):
    return client.post("/predict", json={**EMPLOYEE, **changes})


def test_health_docs_and_landing_page():
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert client.get("/docs").status_code == client.get("/").status_code == 200


def test_model_info_reports_the_published_metrics():
    assert client.get("/model-info").json()["test_metrics"] == pytest.approx(
        {"accuracy": 0.8333, "roc_auc": 0.7858, "attrition_recall": 0.3404}, abs=0.01)


def test_prediction_lists_the_fields_it_filled_in():
    body = predict(Department="Sales").json()
    assert 0 <= body["attrition_probability"] <= 1
    assert body["risk_level"] == ("high" if body["attrition_probability"] > 0.5 else "low")
    assert "JobRole" in body["defaulted_fields"] and "Department" not in body["defaulted_fields"]


def test_overtime_raises_the_risk():
    assert predict(OverTime="Yes").json()["attrition_probability"] > predict().json()["attrition_probability"]


@pytest.mark.parametrize("bad", [{"Age": 12}, {"JobSatisfaction": 9}, {"OverTime": "maybe"}, {"Salary": 1}, {"MonthlyIncome": -5}])
def test_bad_input_is_rejected(bad):
    assert predict(**bad).status_code == 422


def test_missing_required_field_is_rejected():
    assert client.post("/predict", json={"Age": 34}).status_code == 422

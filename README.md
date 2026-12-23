# Employee attrition prediction API

[![tests](https://github.com/Jaydeep655/mlops-deployed-api/actions/workflows/tests.yml/badge.svg)](https://github.com/Jaydeep655/mlops-deployed-api/actions/workflows/tests.yml)

**Live API:** https://attrition-prediction-api-1gi1.onrender.com/docs (free hosting: the first request can take about a minute)

A REST API that serves a scikit-learn Random Forest with FastAPI, Pydantic validation, Swagger docs and Docker. The
model and its evaluation are explained in [hr-attrition-predictor](https://github.com/Jaydeep655/hr-attrition-predictor).

![Landing page with a live prediction](docs/demo.png)

## How it works

```mermaid
flowchart LR
    D[data.csv] --> T[train.py] --> M[attrition_model.joblib<br/>model, encoders, defaults, metrics]
    M --> A
    C[Client] -->|POST /predict| V[Pydantic validation]
    V -->|invalid: 422| C
    V --> A[FastAPI app] -->|score, risk level,<br/>defaulted fields| C
    subgraph Docker container on Render
        V
        A
    end
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Attrition score for one employee |
| `GET /model-info` | Test metrics and model features |
| `GET /health` | Health check |
| `GET /docs` | Interactive Swagger UI |

```bash
curl -X POST https://attrition-prediction-api-1gi1.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Age": 34, "MonthlyIncome": 5500, "JobSatisfaction": 3, "YearsAtCompany": 4, "OverTime": "Yes"}'
```

## Design choices

- **Strict input:** out-of-range values, unknown categories and misspelt field names are rejected with a clear error.
- **No silent guesses:** five fields are required; any other input left out is filled with a typical value and listed in
  `defaulted_fields`.
- **One bundle:** the model, encoders, defaults and test metrics are saved together, so they cannot drift apart.

Test set: 83.3% accuracy, 0.786 ROC-AUC, 34.0% recall on employees who left.

## Run it

```bash
docker build -t attrition-api .
docker run -p 8000:8000 attrition-api
```

Without Docker: `pip install -r requirements.txt`, then `uvicorn main:app`. `python train.py` rebuilds the model and
`render.yaml` deploys it to Render's free plan.

## Tests

`pytest` covers the endpoints, the published metrics, defaulted fields and rejected input. GitHub Actions runs it on
every push.

Built by [Jaydeep Dandiwala](https://github.com/Jaydeep655).

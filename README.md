# Employee Attrition Prediction API

REST API serving a scikit-learn Random Forest, with Pydantic validation, Swagger docs and a Docker image.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Attrition score for one employee |
| `GET /model-info` | Test metrics and model features |
| `GET /health` | Health check |
| `GET /docs` | Interactive Swagger UI |

Five fields are required. Any other model input you leave out is filled with a typical value and listed in `defaulted_fields`.

## Run
```
docker build -t attrition-api .
docker run -p 8000:8000 attrition-api
```
Or without Docker: `pip install -r requirements.txt`, then `uvicorn main:app`. Run `python train.py` to rebuild the model. `render.yaml` deploys it to Render's free plan.

Test set: 83.3% accuracy, 0.786 ROC-AUC, 34.0% recall on employees who left.

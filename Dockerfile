FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py landing.html attrition_model.joblib ./

EXPOSE 8000
# Hosts such as Render set PORT; 8000 is the local default
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

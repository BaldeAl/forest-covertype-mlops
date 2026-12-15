# Image legere avec Python 3.12 (meme pattern que le TP2)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_ALLOW_FILE_STORE=true \
    MLRUNS_DIR=/app/mlruns \
    MODEL_NAME=ForestCoverModel \
    MODEL_ALIAS=production

WORKDIR /app

# 1) Dependances d'abord : couche mise en cache tant que requirements.txt ne bouge pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Le code de l'API, le modele (mlruns/) et la reference pour la derive
COPY api/ api/
COPY mlruns/ mlruns/
COPY data/processed/X_test.csv data/processed/X_test.csv
RUN mkdir -p reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

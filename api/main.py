"""
main.py - API FastAPI qui sert le modele Forest Covertype
=========================================================
Endpoints :
  GET  /              -> infos generales
  GET  /health        -> etat de l'API + version du modele
  POST /predict       -> type de foret pour 1 parcelle
  POST /predict/batch -> predictions pour plusieurs parcelles
  GET  /drift-report  -> rapport Evidently (HTML)

Lancer (depuis la racine du projet) :
  uvicorn api.main:app --reload       (ou : python -m api.main)
  Swagger UI : http://localhost:8000/docs
"""

import csv
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from api.drift import MONITORED, PREDICTIONS_LOG, REPORTS_DIR, generate_drift_report
from api.model_loader import MODEL_NAME, load_production_model
from api.schemas import CLASS_LABELS, FEATURES, CoverFeatures, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("covertype-api")


# Chargement du modele UNE fois au demarrage
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model, app.state.model_info = None, {}
    try:
        app.state.model, app.state.model_info = load_production_model()
    except Exception as exc:
        # L'API demarre quand meme : /health dira ce qui ne va pas
        logger.error("Impossible de charger le modele : %s", exc)
        app.state.model_info = {"error": str(exc)}
    yield


# Creation de l'application
app = FastAPI(
    title="Forest Covertype API",
    description="Projet MLOps - type de foret predit depuis le MLflow Registry, monitore avec Evidently",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_model():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="Modele non charge, voir /health")
    return app.state.model


def _log_predictions(rows: List[CoverFeatures], preds):
    """Trace des requetes (12 colonnes decodees) : la matiere premiere du monitoring."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    new_file = not os.path.isfile(PREDICTIONS_LOG)
    with open(PREDICTIONS_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", *MONITORED, "prediction"])
        now = datetime.now().isoformat(timespec="seconds")
        for row, pred in zip(rows, preds):
            values = row.to_monitoring_row()
            writer.writerow([now, *[values[c] for c in MONITORED], int(pred)])


def _predict(rows: List[CoverFeatures]) -> List[PredictionResponse]:
    model = _get_model()
    X = pd.DataFrame([r.to_model_row() for r in rows])[FEATURES]   # 54 colonnes, ordre d'entrainement
    probas = model.predict_proba(X)
    classes = [int(c) for c in model.classes_]
    preds = [classes[p.argmax()] for p in probas]
    _log_predictions(rows, preds)
    version = app.state.model_info.get("version", "?")
    return [PredictionResponse(
        cover_type=pred,
        label=CLASS_LABELS[pred][0],
        label_fr=CLASS_LABELS[pred][1],
        confidence=round(float(p.max()), 4),
        probabilities={str(c): round(float(v), 4) for c, v in zip(classes, p)},
        model_version=version,
    ) for pred, p in zip(preds, probas)]


# -- Endpoints -------------------------------------------------------------------
@app.get("/")
def root():
    return {"message": "Forest Covertype API - projet MLOps", "docs": "/docs", "health": "/health"}


# Endpoint /health
@app.get("/health")
def health():
    loaded = app.state.model is not None
    info = {"status": "ok" if loaded else "degraded", "model_loaded": loaded,
            "model_name": MODEL_NAME, **app.state.model_info}
    if loaded:
        info["classes"] = [int(c) for c in app.state.model.classes_]
    return info


# Endpoint /predict
@app.post("/predict", response_model=PredictionResponse)
def predict(features: CoverFeatures):
    return _predict([features])[0]


@app.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(items: List[CoverFeatures]):
    if not items:
        raise HTTPException(status_code=400, detail="Liste vide")
    if len(items) > 1000:
        raise HTTPException(status_code=400, detail="1000 parcelles maximum par requete")
    return _predict(items)


# Endpoint /drift-report
@app.get("/drift-report")
def drift_report(
    source: str = Query("simulated", pattern="^(simulated|production)$",
                        description="simulated = derive artificielle, production = requetes recues"),
    magnitude: float = Query(300, ge=0, le=1500, description="Metres ajoutes a Elevation (mode simulated)"),
):
    try:
        path, summary = generate_drift_report(source=source, magnitude=magnitude)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    logger.info("Rapport de derive genere : %s", summary)
    headers = {"X-Drifted-Columns": ",".join(summary["drifted_columns"]),
               "X-Drift-Share": str(summary["drift_share"])}
    return FileResponse(path, media_type="text/html", headers=headers)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
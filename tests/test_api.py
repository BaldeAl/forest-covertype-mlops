# -*- coding: utf-8 -*-
"""
test_api.py - Tests automatiques de l'API
Pour cela il faut lancer depuis la racine : pytest -v
Prerequis : un modele ForestCoverModel@production dans mlruns/ et data/processed/X_test.csv
"""

from fastapi.testclient import TestClient

from api.main import app
from api.schemas import FEATURES, CoverFeatures

SAMPLE = {"Elevation": 2596, "Aspect": 51, "Slope": 3,
          "Horizontal_Distance_To_Hydrology": 258, "Vertical_Distance_To_Hydrology": 0,
          "Horizontal_Distance_To_Roadways": 510, "Hillshade_9am": 221, "Hillshade_Noon": 232,
          "Hillshade_3pm": 148, "Horizontal_Distance_To_Fire_Points": 6279,
          "wilderness_area": 1, "soil_type": 29}


def test_one_hot_conversion():
    """12 champs -> 54 colonnes, une seule zone et un seul sol a 1, decalage UCI -> sklearn."""
    row = CoverFeatures(**SAMPLE).to_model_row()
    assert list(row) == FEATURES and len(row) == 54
    assert row["Wilderness_Area_0"] == 1 and sum(row[f"Wilderness_Area_{i}"] for i in range(4)) == 1
    assert row["Soil_Type_28"] == 1 and sum(row[f"Soil_Type_{i}"] for i in range(40)) == 1


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_predict():
    with TestClient(app) as client:
        r = client.post("/predict", json=SAMPLE)
        assert r.status_code == 200
        body = r.json()
        assert 1 <= body["cover_type"] <= 7
        assert abs(sum(body["probabilities"].values()) - 1) < 0.01
        assert body["confidence"] == max(body["probabilities"].values())


def test_predict_invalid_input():
    with TestClient(app) as client:
        assert client.post("/predict", json={**SAMPLE, "Aspect": 400}).status_code == 422   # > 360 deg
        assert client.post("/predict", json={**SAMPLE, "soil_type": 41}).status_code == 422  # 40 sols max


def test_predict_batch():
    with TestClient(app) as client:
        r = client.post("/predict/batch", json=[SAMPLE, {**SAMPLE, "Elevation": 3600}])
        assert r.status_code == 200
        assert len(r.json()) == 2


def test_drift_report_simulated():
    with TestClient(app) as client:
        r = client.get("/drift-report", params={"magnitude": 300})
        assert r.status_code == 200
        assert "Elevation" in r.headers["X-Drifted-Columns"]
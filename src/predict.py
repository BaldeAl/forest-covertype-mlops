"""
predict.py - Pour Charger le modèle @production et prédire une parcelle
==================================================================
Simule ce que fera l'API : charge ForestCoverModel@production depuis le Registry
et prédit le type de forêt pour une parcelle d'exemple.

PRÉREQUIS : train.py lancé, alias "production" posé (automatique si auto_promote: true)
Lancer ensuite : python src/predict.py
"""

import os
import sys

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402

from api.schemas import CLASS_LABELS, FEATURES, CoverFeatures  # noqa: E402

MODEL_URI = "models:/ForestCoverModel@production"   # alias (MLflow 3), pas l'ancien stage /Production

SAMPLE = CoverFeatures(
    Elevation=2596, Aspect=51, Slope=3,
    Horizontal_Distance_To_Hydrology=258, Vertical_Distance_To_Hydrology=0,
    Horizontal_Distance_To_Roadways=510, Hillshade_9am=221, Hillshade_Noon=232,
    Hillshade_3pm=148, Horizontal_Distance_To_Fire_Points=6279,
    wilderness_area=1, soil_type=29,
)


def main():
    mlflow.set_tracking_uri("file:" + os.path.abspath("mlruns").replace("\\", "/"))
    print(f"[predict] Chargement : {MODEL_URI}")
    model = mlflow.sklearn.load_model(MODEL_URI)
    print(f"[predict] ✓ Modèle chargé : {type(model).__name__}")

    X = pd.DataFrame([SAMPLE.to_model_row()])[FEATURES]   # 12 champs → 54 colonnes ordonnées
    proba = model.predict_proba(X)[0]
    pred = int(model.classes_[proba.argmax()])
    en, fr = CLASS_LABELS[pred]
    print(f"\n[predict] Classe prédite : {pred} · {fr} ({en}) — confiance {proba.max():.0%}")
    for c, p in sorted(zip(model.classes_, proba), key=lambda t: -t[1]):
        print(f"   {int(c)} {CLASS_LABELS[int(c)][1]:<16} {p:6.1%}  {'█' * int(p * 40)}")


if __name__ == "__main__":
    main()

"""
train.py - Entraînement de 3 classifieurs avec tracking MLflow
==============================================================
  1. Charge les splits depuis data/processed/
  2. Entraîne 3 modèles (LogReg, RandomForest, HistGradientBoosting)
  3. Logue dans MLflow : paramètres, accuracy, F1 macro, F1 pondéré, matrice de confusion
  4. Écrit metrics/scores.json (pour dvc metrics)
  5. Enregistre le meilleur (F1 macro) dans le Registry → ForestCoverModel
     et pose l'alias "production" si registry.auto_promote = true

On va lancer : python src/train.py   ou   dvc repro
Puis   : mlflow ui --backend-store-uri ./mlruns   → http://localhost:5000
"""

import json
import os

# MLflow 3.x refuse le file store ./mlruns sauf autorisation explicite (même réglage côté API)
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,  # noqa: E402
                             f1_score)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

EXPERIMENT_NAME = "forest_covertype"
MLRUNS_DIR = os.path.abspath("mlruns")


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_data():
    X_train = pd.read_csv("data/processed/X_train.csv")
    X_test = pd.read_csv("data/processed/X_test.csv")
    y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
    y_test = pd.read_csv("data/processed/y_test.csv").squeeze()
    return X_train, X_test, y_train, y_test


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
    }


def build_models(params):
    """Les 3 runs : chaque modèle est construit à partir de sa section de params.yaml."""
    lr = params["logistic_regression"]
    return {
        # Échelles très différentes (0–255 vs 0–7000 m) → normaliser, sinon pas de convergence
        "logistic_regression": (make_pipeline(StandardScaler(), LogisticRegression(**lr)), lr),
        "random_forest": (RandomForestClassifier(**params["random_forest"]), params["random_forest"]),
        "hist_gradient_boosting": (HistGradientBoostingClassifier(**params["hist_gradient_boosting"]),
                                   params["hist_gradient_boosting"]),
    }


def train_and_log(model, name, model_params, data_params, X_train, X_test, y_train, y_test):
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(model_params)
        mlflow.log_params({"model_type": name, **{f"data_{k}": v for k, v in data_params.items()}})

        print(f"\n[train] Entraînement : {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)
        mlflow.log_metrics(metrics)
        train_metrics = {f"train_{k}": v for k, v in
                         compute_metrics(y_train, model.predict(X_train)).items()}
        mlflow.log_metrics(train_metrics)
        metrics.update(train_metrics)
        print("[train]   " + " | ".join(f"{k}={v:.4f}" for k, v in train_metrics.items()))

        # Matrice de confusion (normalisée par ligne) en artefact
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, normalize="true",
                                                values_format=".2f", cmap="Greens", ax=ax)
        ax.set_title(f"Matrice de confusion — {name}")
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        # pickle : plus simple à relire que skops (format par défaut de MLflow 3)
        info = mlflow.sklearn.log_model(sk_model=model, name=name, serialization_format="pickle")
        # MLflow 3 : le modèle loggé a sa propre URI (models:/m-...), c'est elle qu'on enregistre
        return run.info.run_id, info.model_uri, metrics


def register_best(model_uri, best_name, registry):
    model_name = registry["model_name"]
    result = mlflow.register_model(model_uri, model_name)
    print(f"\n[register] ✓ {model_name} version {result.version} ({best_name})")
    if registry.get("auto_promote"):
        MlflowClient().set_registered_model_alias(model_name, "production", result.version)
        print(f"[register] ✓ Alias 'production' → version {result.version}")
    else:
        print("[register] Pose l'alias 'production' dans l'UI MLflow (Models → version → Aliases)")


def main():
    mlflow.set_tracking_uri("file:" + MLRUNS_DIR.replace("\\", "/"))
    mlflow.set_experiment(EXPERIMENT_NAME)

    params = load_params()
    X_train, X_test, y_train, y_test = load_data()
    print(f"[main] X_train {X_train.shape} | X_test {X_test.shape}")

    results = {}
    for name, (model, model_params) in build_models(params).items():
        run_id, model_uri, metrics = train_and_log(model, name, model_params, params["data"],
                                                   X_train, X_test, y_train, y_test)
        results[name] = {"run_id": run_id, "model_uri": model_uri, **metrics}

    # ── Comparaison et choix du meilleur ──────────────────────────
    metric = params["selection"]["metric"]
    print("\n" + "=" * 62)
    print(f"{'Modèle':<26}{'accuracy':>11}{'f1_macro':>11}{'f1_weighted':>13}")
    print("=" * 62)
    for name, r in results.items():
        print(f"{name:<26}{r['accuracy']:>11.4f}{r['f1_macro']:>11.4f}{r['f1_weighted']:>13.4f}")
    best = max(results, key=lambda k: results[k][metric])
    print(f"\n[main] ✓ Meilleur modèle sur {metric} : {best}")

    os.makedirs("metrics", exist_ok=True)
    with open("metrics/scores.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best, "selection_metric": metric,
                   **{f"best_{k}": results[best][k] for k in ("accuracy", "f1_macro", "f1_weighted")},
                   "all_models": results}, f, indent=2)
    print("[main] ✓ metrics/scores.json écrit")

    register_best(results[best]["model_uri"], best, params["registry"])


if __name__ == "__main__":
    main()
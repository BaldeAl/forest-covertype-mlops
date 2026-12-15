"""
model_loader.py - Chargement du modele depuis le MLflow Registry
================================================================
Strategie en 2 temps :
  1. On essaie l'URI officielle du Registry : models:/ForestCoverModel@production
  2. Si ca echoue, on retrouve le modele directement dans le dossier mlruns/

Pourquoi le plan B ?
  Le file store MLflow enregistre des chemins ABSOLUS dans ses meta.yaml
  Des qu'on copie mlruns/ ailleurs (dossier TP2, conteneur Docker /app/mlruns),
  ces chemins n'existent plus et l'URI du Registry casse.
  Le plan B relit les meta.yaml et reconstruit le chemin relatif au mlruns/ actuel.
"""

import glob
import logging
import os

# MLflow >= 3.x refuse le file store (./mlruns) sauf si on l'autorise explicitement
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import yaml  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("MODEL_NAME", "ForestCoverModel")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
MLRUNS_DIR = os.path.abspath(os.getenv("MLRUNS_DIR", "mlruns"))


def _read_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_version(model_dir):
    """Trouve la version pointee par l'alias (MLflow 3) ou le stage Production (MLflow 2)."""
    meta = _read_yaml(os.path.join(model_dir, "meta.yaml"))
    version = (meta.get("aliases") or {}).get(MODEL_ALIAS)

    alias_file = os.path.join(model_dir, "aliases", MODEL_ALIAS)
    if version is None and os.path.isfile(alias_file):
        with open(alias_file, "r", encoding="utf-8") as f:
            version = f.read().strip()

    if version is None:  # ancien systeme de stages (MLflow 2.x)
        for vdir in sorted(glob.glob(os.path.join(model_dir, "version-*"))):
            if _read_yaml(os.path.join(vdir, "meta.yaml")).get("current_stage") == "Production":
                version = vdir.rsplit("-", 1)[-1]

    if version is None:
        raise RuntimeError(
            f"Aucune version avec l'alias '{MODEL_ALIAS}' pour {MODEL_NAME}. "
            "Relance src/train.py ou pose l'alias dans l'UI MLflow."
        )
    return str(version)


def _find_local_model_path():
    """Plan B : reconstruit le chemin du modele a partir des meta.yaml de mlruns/."""
    model_dir = os.path.join(MLRUNS_DIR, "models", MODEL_NAME)
    if not os.path.isdir(model_dir):
        raise RuntimeError(f"Modele '{MODEL_NAME}' introuvable dans {MLRUNS_DIR}/models/")

    version = _resolve_version(model_dir)
    vmeta = _read_yaml(os.path.join(model_dir, f"version-{version}", "meta.yaml"))

    # MLflow 3.x : mlruns/<experiment_id>/models/<model_id>/artifacts
    model_id = vmeta.get("model_id")
    if model_id:
        hits = glob.glob(os.path.join(MLRUNS_DIR, "*", "models", model_id, "artifacts"))
        if hits:
            return hits[0], version

    # MLflow 2.x : mlruns/<experiment_id>/<run_id>/artifacts/<nom_du_modele>
    run_id, source = vmeta.get("run_id"), vmeta.get("source", "")
    if "/artifacts/" in source:
        rel = source.split("/artifacts/", 1)[1]
    elif source.startswith("runs:/"):
        rel = "/".join(source.split("/")[3:])
    else:
        rel = ""
    if run_id and rel:
        hits = glob.glob(os.path.join(MLRUNS_DIR, "*", run_id, "artifacts", rel))
        if hits:
            return hits[0], version

    raise RuntimeError(f"Artefacts de la version {version} introuvables dans {MLRUNS_DIR}")


def load_production_model():
    """Retourne (modele, infos) ; infos sert a l'endpoint /health."""
    mlflow.set_tracking_uri("file:" + MLRUNS_DIR.replace("\\", "/"))
    uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

    try:
        model = mlflow.sklearn.load_model(uri)
        version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
        logger.info("Modele charge depuis le Registry : %s (version %s)", uri, version)
        return model, {"source": "registry", "uri": uri, "version": str(version)}
    except Exception as exc:  # chemins absolus casses apres copie de mlruns/
        logger.warning("Registry inaccessible (%s) -> recherche locale dans mlruns/", exc.__class__.__name__)

    path, version = _find_local_model_path()
    model = mlflow.sklearn.load_model(path)
    logger.info("Modele charge depuis %s (version %s)", path, version)
    return model, {"source": "local_mlruns", "uri": uri, "version": version}
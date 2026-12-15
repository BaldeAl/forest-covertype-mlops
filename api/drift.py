# -*- coding: utf-8 -*-
"""
drift.py - Detection de derive avec Evidently
=============================================
On surveille 12 colonnes "decodees" (et non les 54) :
  les 10 mesures numeriques + Wilderness_Area (1-4) + Soil_Type (1-40)
-> 44 colonnes binaires = 44 tests statistiques = beaucoup de fausses alertes.

Reference : la moitie d'un echantillon de X_test (donnees "connues" du modele)
Courant   : soit l'autre moitie avec une derive simulee (Elevation + N metres),
            soit les vraies requetes recues par l'API (reports/predictions.csv)

On va lancer (depuis la racine du projet) :
  python api/drift.py                     # derive simulee : Elevation + 300 m
  python api/drift.py --magnitude 0       # cas temoin : aucune derive
"""

import argparse
import os
import sys
from datetime import datetime

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from api.schemas import NUMERIC, SOILS, WILDERNESS  # noqa: E402

CATEGORICAL = ["Wilderness_Area", "Soil_Type"]
MONITORED = NUMERIC + CATEGORICAL                    # les 12 colonnes surveillees
REFERENCE_PATH = os.getenv("REFERENCE_PATH", "data/processed/X_test.csv")
REPORTS_DIR = os.getenv("REPORTS_DIR", "reports")
PREDICTIONS_LOG = os.path.join(REPORTS_DIR, "predictions.csv")
REFERENCE_ROWS = 10_000          # un echantillon suffit, et le rapport reste rapide
MIN_PRODUCTION_ROWS = 30
PVALUE_METHODS = {"ks", "chisquare", "z", "anderson", "fisher_exact", "cramer_von_mises",
                  "g_test", "mannw", "t_test", "empirical_mmd"}


def decode_one_hot(df54: pd.DataFrame) -> pd.DataFrame:
    """54 colonnes -> 12 colonnes : on retrouve la zone et le sol a partir du one-hot."""
    out = df54[NUMERIC].copy()
    out["Wilderness_Area"] = df54[WILDERNESS].to_numpy().argmax(axis=1) + 1   # 1 a 4
    out["Soil_Type"] = df54[SOILS].to_numpy().argmax(axis=1) + 1              # 1 a 40 (numerotation UCI)
    return out


def load_reference_and_holdout(seed=42):
    df = pd.read_csv(REFERENCE_PATH)
    df = df.sample(n=min(REFERENCE_ROWS, len(df)), random_state=seed)
    df = decode_one_hot(df)
    reference = df.sample(frac=0.5, random_state=seed)
    holdout = df.drop(reference.index)
    return reference.reset_index(drop=True), holdout.reset_index(drop=True)


# Pour simuler une derive sur Elevation
def simulate_drift(data, magnitude=300.0):
    """Les parcelles observees sont plus hautes de `magnitude` metres (rechauffement)."""
    drifted = data.copy()
    drifted["Elevation"] = drifted["Elevation"] + magnitude
    return drifted


def load_production_data():
    if not os.path.isfile(PREDICTIONS_LOG):
        raise ValueError("Aucune requete loggee : appelle /predict avant de generer le rapport.")
    df = pd.read_csv(PREDICTIONS_LOG)
    if len(df) < MIN_PRODUCTION_ROWS:
        raise ValueError(f"Seulement {len(df)} requetes loggees, il en faut au moins {MIN_PRODUCTION_ROWS}.")
    return df[MONITORED]


def _as_dataset(df):
    """Indique a Evidently quelles colonnes sont numeriques et lesquelles sont categorielles."""
    df = df.copy()
    for c in CATEGORICAL:
        df[c] = df[c].astype(int).astype(str)
    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    return Dataset.from_pandas(df, data_definition=definition)


def _summarize(result):
    summary = {"drifted_columns": [], "drift_share": 0.0, "dataset_drift": False}
    for m in result.dict()["metrics"]:
        cfg, value = m.get("config", {}), m.get("value")
        if cfg.get("type", "").endswith("DriftedColumnsCount"):
            summary["drift_share"] = round(float(value["share"]), 3)
            summary["dataset_drift"] = float(value["share"]) >= cfg.get("drift_share", 0.5)
        elif cfg.get("type", "").endswith("ValueDrift"):
            method, threshold = cfg.get("method", ""), cfg.get("threshold", 0)
            is_pvalue = method in PVALUE_METHODS or "p_value" in method
            drifted = value < threshold if is_pvalue else value > threshold
            if drifted:
                summary["drifted_columns"].append(cfg.get("column"))
    return summary


# Pour generer le rapport Evidently
def generate_drift_report(source="simulated", magnitude=300.0, output_path=None):
    """Genere le rapport HTML et retourne (chemin, resume)."""
    reference, holdout = load_reference_and_holdout()
    current = load_production_data() if source == "production" else simulate_drift(holdout, magnitude)

    # Peu de requetes en production -> tests a p-value (plus fiables sur petits echantillons)
    drift_preset = DataDriftPreset(method="ks", cat_method="chisquare") if source == "production" else DataDriftPreset()
    report = Report([drift_preset, DataSummaryPreset()])
    result = report.run(current_data=_as_dataset(current), reference_data=_as_dataset(reference))

    os.makedirs(REPORTS_DIR, exist_ok=True)
    if output_path is None:
        output_path = os.path.join(REPORTS_DIR, f"drift_report_{source}.html")
    result.save_html(output_path)

    summary = _summarize(result)
    summary.update({"source": source, "rows_current": len(current), "rows_reference": len(reference),
                    "report": output_path, "generated_at": datetime.now().isoformat(timespec="seconds")})
    if source == "simulated":
        summary["magnitude"] = magnitude
    return output_path, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rapport de derive Evidently")
    parser.add_argument("--source", choices=["simulated", "production"], default="simulated")
    parser.add_argument("--magnitude", type=float, default=300.0, help="metres ajoutes a Elevation")
    args = parser.parse_args()

    path, summary = generate_drift_report(args.source, args.magnitude)
    print(f"[drift] Rapport : {path}")
    print(f"[drift] Colonnes en derive : {summary['drifted_columns'] or 'aucune'}")
    print(f"[drift] Part de colonnes en derive : {summary['drift_share']:.0%}")
    print(f"[drift] Derive globale du dataset : {'OUI' if summary['dataset_drift'] else 'non'}")
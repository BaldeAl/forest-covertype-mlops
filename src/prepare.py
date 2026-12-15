"""
prepare.py - Chargement, échantillonnage et split des données
=============================================================
  1. Charge Forest Covertype (sklearn) : 581 012 parcelles, 54 features, cible Cover_Type (1 à 7)
  2. Sauvegarde le dataset brut dans data/raw/covtype.csv
  3. Tire un échantillon stratifié de `sample_size` lignes (si demandé dans params.yaml)
  4. Fait un split train/test STRATIFIÉ (classes très déséquilibrées)
  5. Sauvegarde les 4 CSV dans data/processed/  → versionnés par DVC

On va lancer: python src/prepare.py   ou   dvc repro prepare
"""

import os

import pandas as pd
import yaml
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split

TARGET = "Cover_Type"


def load_params():
    with open("params.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)["data"]


def prepare():
    params = load_params()
    sample_size = params.get("sample_size")
    test_size = params["test_size"]
    random_state = params["random_state"]
    print(f"[prepare] sample_size={sample_size}, test_size={test_size}, random_state={random_state}")

    #---------- Chargement du dataset Forest Covertype ----------------
    # 1er lancement : téléchargement (~11 Mo compressés) dans ~/scikit_learn_data
    print("[prepare] Chargement de Forest Covertype...")
    df = fetch_covtype(as_frame=True).frame
    df[TARGET] = df[TARGET].astype(int)
    print(f"[prepare] Shape du dataset complet : {df.shape}")
    print("[prepare] Répartition des classes (%) :")
    print((df[TARGET].value_counts(normalize=True).sort_index() * 100).round(2).to_string())

    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/raw/covtype.csv", index=False)

    # ---------- Échantillon stratifié (pour itérer vite pendant le développement) ----------
    if sample_size and sample_size < len(df):
        df, _ = train_test_split(df, train_size=sample_size, stratify=df[TARGET],
                                 random_state=random_state)
        print(f"[prepare] Échantillon stratifié : {len(df)} lignes")

    # ---------- Split train / test stratifié ----------
    X = df.drop(columns=TARGET)          # 54 features, dans l'ordre sklearn
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"[prepare] Train : {len(X_train)} | Test : {len(X_test)}")

    X_train.to_csv("data/processed/X_train.csv", index=False)
    X_test.to_csv("data/processed/X_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
    print("[prepare] ✓ Fichiers sauvegardés dans data/")


if __name__ == "__main__":
    prepare()

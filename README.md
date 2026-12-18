# Forest Covertype - Pipeline MLOps de classification

**Projet MLOps · MSc Data Management & AI for Business - INSEEC Paris · Groupe 1**

Alsény BALDE · Imane BENNACEUR · Dean DRAGIC · Nina SALHI

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![DVC](https://img.shields.io/badge/DVC-pipeline-945DD6) ![MLflow](https://img.shields.io/badge/MLflow-3-0194E2) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![Docker](https://img.shields.io/badge/Docker-conteneur-2496ED) ![Evidently](https://img.shields.io/badge/Evidently-monitoring-ED0400)

---

## Sommaire

- [Forest Covertype - Pipeline MLOps de classification](#forest-covertype---pipeline-mlops-de-classification)
  - [Sommaire](#sommaire)
  - [1. Résumé](#1-résumé)
  - [2. Le problème et les données](#2-le-problème-et-les-données)
    - [Le dataset](#le-dataset)
    - [Les 7 classes, fortement déséquilibrées](#les-7-classes-fortement-déséquilibrées)
    - [La variable la plus discriminante : l'altitude](#la-variable-la-plus-discriminante--laltitude)
  - [3. Architecture](#3-architecture)
  - [4. Pipeline de données (DVC)](#4-pipeline-de-données-dvc)
  - [5. Entraînement et suivi des expériences (MLflow)](#5-entraînement-et-suivi-des-expériences-mlflow)
    - [Les trois modèles comparés](#les-trois-modèles-comparés)
    - [Résultats](#résultats)
    - [Registry](#registry)
  - [6. API de prédiction (FastAPI)](#6-api-de-prédiction-fastapi)
    - [Choix de conception : un contrat de 12 champs au lieu de 54 colonnes](#choix-de-conception--un-contrat-de-12-champs-au-lieu-de-54-colonnes)
  - [7. Tests](#7-tests)
  - [8. Conteneurisation (Docker)](#8-conteneurisation-docker)
  - [9. Monitoring de la dérive (Evidently)](#9-monitoring-de-la-dérive-evidently)
  - [10. Reproduire le projet](#10-reproduire-le-projet)
  - [11. Structure du dépôt](#11-structure-du-dépôt)
  - [12. Correspondance avec les critères du rendu](#12-correspondance-avec-les-critères-du-rendu)
  - [13. Limites et pistes d'amélioration](#13-limites-et-pistes-damélioration)

---

## 1. Résumé

Nous prédisons le **type de couverture forestière** (7 classes) d'une parcelle de 30 m × 30 m à partir de mesures cartographiques du terrain. Le cœur du projet n'est pas le modèle lui-même mais **tout ce qui l'entoure** pour le rendre exploitable :

| Besoin | Réponse | Outil |
|--------|---------|-------|
| Savoir sur quelles données un modèle a été entraîné | Données et pipeline versionnés, réexécution incrémentale | **DVC** |
| Comparer des modèles de façon traçable | 3 runs loggés (paramètres, métriques, artefacts), meilleur modèle au Registry | **MLflow** |
| Utiliser le modèle depuis une application | API REST avec validation des entrées | **FastAPI** |
| Garantir que l'API marche partout pareil | Image Docker autonome | **Docker** |
| Savoir quand le modèle n'est plus fiable | Détection de dérive des données en production | **Evidently** |

**Résultat :** le modèle retenu est **HistGradientBoosting** avec un F1 macro de **77,4 %** et une accuracy de **84,8 %** sur le jeu de test (voir [section 5](#5-entraînement-et-suivi-des-expériences-mlflow)).

---

## 2. Le problème et les données

### Le dataset

**Forest Covertype** (UCI, accessible via `sklearn.datasets.fetch_covtype`) : 581 012 parcelles de la forêt nationale de Roosevelt (Colorado, États-Unis), sans valeurs manquantes.

| Groupe de variables | Nb | Contenu |
|---------------------|----|---------|
| Mesures numériques | 10 | Altitude, orientation, pente, distances horizontale et verticale à l'eau, distance à la route, ombrage à 9 h / 12 h / 15 h, distance aux départs de feu |
| Zone protégée | 4 | Variable catégorielle encodée en one-hot (`Wilderness_Area_0..3`) |
| Type de sol | 40 | Variable catégorielle encodée en one-hot (`Soil_Type_0..39`) |
| **Cible** `Cover_Type` | 1 | 7 classes (1 à 7) |

### Les 7 classes, fortement déséquilibrées

| Classe | Type de forêt | Part |
|--------|---------------|------|
| 1 | Épicéa / sapin (Spruce/Fir) | 36,5 % |
| 2 | Pin tordu (Lodgepole Pine) | 48,8 % |
| 3 | Pin ponderosa | 6,2 % |
| 4 | Peuplier / saule (Cottonwood/Willow) | 0,5 % |
| 5 | Tremble (Aspen) | 1,6 % |
| 6 | Douglas (Douglas-fir) | 3,0 % |
| 7 | Krummholz | 3,5 % |

![Répartition des classes](docs/images/class_distribution.png)

Deux classes représentent 85 % des données : un modèle qui répondrait toujours « classe 2 » atteindrait déjà ~49 % d'accuracy. Nous en tirons deux choix :

- **Split stratifié** (échantillonnage et train/test), pour que les classes rares soient présentes dans le test ;
- **F1 macro comme critère de sélection** : chaque classe pèse autant, quelle que soit sa fréquence.

### La variable la plus discriminante : l'altitude

![Altitude par classe](docs/images/elevation_by_class.png)

Chaque essence occupe un étage d'altitude : c'est la feature que nous utilisons pour simuler la dérive en [section 9](#9-monitoring-de-la-dérive-evidently).

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph T["Entraînement (local)"]
        P[params.yaml] --> PR[src/prepare.py]
        PR --> D[(data/ versionné par DVC)]
        D --> TR[src/train.py]
        P --> TR
        TR --> ML[(MLflow : 3 runs)]
        ML --> R[Registry<br/>ForestCoverModel@production]
    end
    subgraph S["Service (Docker)"]
        LO[model_loader.py] --> API[FastAPI<br/>api/main.py]
        API --> LOG[(reports/predictions.csv)]
        LOG --> DR[drift.py<br/>Evidently]
    end
    R -- chargé au démarrage --> LO
    C[Client / Swagger] -- POST /predict --> API
    API -- classe + probabilités --> C
    DR -. dérive détectée : dvc repro .-> PR
```

Le projet est organisé en deux blocs : `src/` contient tout ce qui produit le modèle, `api/` tout ce qui le sert. Seul `api/` (avec le modèle et un jeu de référence) part dans l'image Docker.

---

## 4. Pipeline de données (DVC)

```mermaid
flowchart LR
    prepare --> train
```

| Stage | Commande | Dépendances | Sorties |
|-------|----------|-------------|---------|
| `prepare` | `python src/prepare.py` | `src/prepare.py`, `params.yaml › data` | `data/raw/covtype.csv`, `data/processed/{X,y}_{train,test}.csv` |
| `train` | `python src/train.py` | `src/train.py`, `data/processed/*`, `params.yaml › modèles, selection, registry` | `metrics/scores.json` (métriques DVC) |

- **`prepare.py`** charge le dataset, tire un échantillon stratifié de `sample_size` lignes (100 000 par défaut pour itérer vite, `null` pour les 581 012 lignes), puis fait un split train/test 80/20 stratifié.
- Tous les réglages sont centralisés dans **`params.yaml`** : `dvc repro` ne relance que les stages dont une dépendance ou un paramètre a changé.
- `dvc metrics show` et `dvc params diff` permettent de comparer deux versions du pipeline.

---

## 5. Entraînement et suivi des expériences (MLflow)

### Les trois modèles comparés

| Run | Modèle | Pourquoi ce choix | Hyperparamètres clés |
|-----|--------|-------------------|----------------------|
| 1 | Régression logistique (+ `StandardScaler`) | Référence linéaire simple ; la normalisation est indispensable (échelles de 0–255 à 0–7 000 m) | `C=1.0`, `max_iter=1000` |
| 2 | Random Forest | Bagging d'arbres, robuste aux variables binaires et non linéaires | `n_estimators=100`, `max_depth=20` (borne la taille du modèle) |
| 3 | HistGradientBoosting | Boosting rapide sur gros volumes | `max_iter=300`, `learning_rate=0.1` |

Pour chaque run, MLflow enregistre les **paramètres**, trois **métriques** (accuracy, F1 macro, F1 pondéré), la **matrice de confusion** (artefact PNG) et le **modèle** sérialisé.

### Résultats

Jeu de test : **20 000** parcelles (20 % d'un échantillon stratifié de 100 000 lignes).

| Modèle | Accuracy | F1 macro | F1 pondéré |
|--------|----------|----------|------------|
| Régression logistique | 72,0 % | 53,7 % | 71,0 % |
| Random Forest | **85,9 %** | 76,8 % | **85,5 %** |
| HistGradientBoosting | 84,8 % | **77,4 %** | 84,7 % |

> Valeurs issues de `metrics/scores.json` (ou `dvc metrics show`).

![Comparaison des runs dans MLflow](docs/images/mlflow_runs.png)
![Comparaison des runs dans MLflow](docs/images/mlflow_runs_metrics.png)

**Modèle retenu : HistGradientBoosting** (F1 macro de 77,4 %).

- **La régression logistique est loin derrière** (F1 macro de 53,7 %) : la frontière entre les essences n'est pas linéaire, ce qui justifie l'usage de modèles à base d'arbres.
- **Le Random Forest a la meilleure accuracy** (85,9 % contre 84,8 %), mais **HistGradientBoosting a le meilleur F1 macro** (77,4 % contre 76,8 %). Il se trompe un peu plus sur les classes majoritaires et un peu moins sur les classes rares. C'est exactement l'arbitrage que le F1 macro est censé favoriser : un modèle choisi sur l'accuracy aurait privilégié le Random Forest.
- **L'écart entre accuracy (≈ 85 %) et F1 macro (≈ 77 %)** montre que les classes rares restent les plus difficiles à prédire.
- L'écart entre les deux modèles d'arbres reste faible (0,6 point de F1 macro). HistGradientBoosting a aussi l'avantage de produire un modèle plus léger qu'une forêt de 100 arbres profonds, ce qui compte pour l'image Docker.


**Écart entre entraînement et test** (métriques `train_*` loggées dans MLflow) :

| Modèle | Accuracy train | Accuracy test | F1 macro train | F1 macro test |
|--------|----------------|---------------|----------------|---------------|
| Régression logistique | 72,3 % | 72,0 % | 53,5 % | 53,7 % |
| Random Forest | 91,8 % | 85,9 % | 88,5 % | 76,8 % |
| HistGradientBoosting | 87,8 % | 84,8 % | 89,1 % | 77,4 % |

- La régression logistique n'a aucun écart : elle sous-apprend.
- Les modèles d'arbres surapprennent modérément (environ 12 points de F1 macro), surtout sur les classes rares.
- La sélection reste faite sur le score test.



### Registry

Le meilleur run (F1 macro maximal) est enregistré sous le nom **`ForestCoverModel`** et reçoit l'alias **`production`**. L'API charge toujours `models:/ForestCoverModel@production` : promouvoir une nouvelle version ne demande aucune modification de code.

![Registry MLflow](docs/images/mlflow_registry.png)

---

## 6. API de prédiction (FastAPI)

| Méthode | Route | Rôle |
|---------|-------|------|
| GET | `/health` | État de l'API, modèle chargé, version |
| POST | `/predict` | Type de forêt pour une parcelle |
| POST | `/predict/batch` | Prédictions pour une liste de parcelles (1 000 max) |
| GET | `/drift-report` | Rapport de dérive Evidently (HTML) |
| GET | `/docs` | Documentation Swagger interactive |

### Choix de conception : un contrat de 12 champs au lieu de 54 colonnes

Le modèle attend 54 colonnes, dont 44 binaires. Les exposer telles quelles serait fragile (rien n'empêcherait d'envoyer deux types de sol à 1). L'API reçoit donc **12 champs lisibles**, validés par Pydantic (bornes physiques, `wilderness_area` de 1 à 4, `soil_type` de 1 à 40), puis reconstruit elle-même les 54 colonnes **dans l'ordre exact de l'entraînement** (`api/schemas.py`). Une entrée hors bornes est rejetée avec une erreur **422** avant d'atteindre le modèle.

**Requête**

```json
POST /predict
{
  "Elevation": 2596, "Aspect": 51, "Slope": 3,
  "Horizontal_Distance_To_Hydrology": 258, "Vertical_Distance_To_Hydrology": 0,
  "Horizontal_Distance_To_Roadways": 510, "Hillshade_9am": 221,
  "Hillshade_Noon": 232, "Hillshade_3pm": 148,
  "Horizontal_Distance_To_Fire_Points": 6279,
  "wilderness_area": 1, "soil_type": 29
}
```

**Réponse**

```json
{
  "cover_type": 5,
  "label": "Aspen",
  "label_fr": "Tremble",
  "confidence": 0.6377,
  "probabilities": {
    "1": 0.0052,
    "2": 0.3561,
    "3": 0.0004,
    "4": 0,
    "5": 0.6377,
    "6": 0.0002,
    "7": 0.0003
  },
  "model_version": "2"
}
```

![Swagger](docs/images/swagger_predict.png)
![Swagger](docs/images/swagger_predict_result.png)

Le modèle est chargé **une seule fois** au démarrage. Si le Registry n'est pas joignable (chemins absolus de MLflow invalides dans le conteneur), `model_loader.py` retrouve la version `production` directement dans le dossier `mlruns/`.

---

## 7. Tests

`tests/test_api.py` — 6 tests exécutés avec `pytest -v` :

| Test | Vérifie |
|------|---------|
| `test_one_hot_conversion` | 12 champs → 54 colonnes, une seule zone et un seul sol à 1, décalage de numérotation UCI (1–40) → sklearn (0–39) |
| `test_health` | L'API démarre et le modèle est chargé |
| `test_predict` | Classe entre 1 et 7, probabilités qui somment à 1 |
| `test_predict_invalid_input` | `Aspect=400` et `soil_type=41` sont rejetés (422) |
| `test_predict_batch` | Prédiction sur plusieurs parcelles |
| `test_drift_report_simulated` | La dérive simulée sur `Elevation` est bien détectée |

```
$ pytest -v
collected 6 items

tests/test_api.py::test_one_hot_conversion PASSED          [ 16%]
tests/test_api.py::test_health PASSED                      [ 33%]
tests/test_api.py::test_predict PASSED                     [ 50%]
tests/test_api.py::test_predict_invalid_input PASSED       [ 66%]
tests/test_api.py::test_predict_batch PASSED               [ 83%]
tests/test_api.py::test_drift_report_simulated PASSED      [100%]

=============== 6 passed in 43.92s ===============
```

**6 tests sur 6 réussis.** La durée (≈ 44 s) vient surtout du chargement du modèle et de la génération du rapport Evidently dans `test_drift_report_simulated`.

---

## 8. Conteneurisation (Docker)

- Image `python:3.12-slim` ; les dépendances sont installées avant le code pour profiter du cache Docker.
- L'image ne contient que le nécessaire : `api/`, `mlruns/` (le modèle) et `X_test.csv` (référence pour la dérive). Les données brutes et le code d'entraînement en sont exclus par `.dockerignore`.
- `docker-compose.yml` monte `mlruns/` et `reports/` : après un réentraînement, un simple redémarrage du conteneur charge le nouveau modèle, sans reconstruire l'image.
- Un `HEALTHCHECK` interroge `/health` toutes les 30 secondes.

```bash
docker compose up --build        # http://localhost:8000/docs
```

---

## 9. Monitoring de la dérive (Evidently)

**Principe :** comparer la distribution des données reçues par le modèle à celle des données qu'il connaît.

- **Référence :** une moitié d'un échantillon du jeu de test.
- **Données courantes :** soit l'autre moitié avec une dérive simulée, soit les vraies requêtes reçues par l'API (loggées dans `reports/predictions.csv`).
- **Colonnes surveillées : 12, et non 54.** Les 44 colonnes binaires sont redécodées en deux variables catégorielles (zone, sol). Lancer 44 tests statistiques sur des colonnes 0/1 produirait surtout de fausses alertes.

**Scénario simulé :** `Elevation + 300 m`, qui modélise des parcelles observées plus haut que celles de l'entraînement (remontée des essences avec le réchauffement).

| Scénario | Colonnes en dérive attendues | Colonnes en dérive obtenues | Part de colonnes en dérive |
|----------|------------------------------|-----------------------------|----------------------------|
| `--magnitude 300` | `Elevation` uniquement | `Elevation` ✅ | 8 % (1 sur 12) |
| `--magnitude 0` (témoin) | aucune | aucune ✅ | 0 % |

**Lecture :** la dérive est détectée **précisément sur la colonne modifiée**, et le cas témoin ne déclenche **aucune fausse alerte**, ce qui valide le choix de surveiller 12 colonnes plutôt que 54.

La **dérive globale du dataset** reste à « non » dans les deux cas : Evidently ne la déclare que si au moins 50 % des colonnes surveillées dérivent, alors qu'ici une seule colonne sur 12 bouge. C'est le comportement voulu : une seule variable qui dérive suffit à lancer une alerte ciblée, sans que tout le jeu de données soit considéré comme différent. Comme `Elevation` est la variable la plus discriminante (voir [section 2](#2-le-problème-et-les-données)), cette dérive justifierait à elle seule un réentraînement.

![Rapport Evidently](docs/images/drift_report.png)
![Rapport Evidently](docs/images/drift_report_1.png)

En production, `GET /drift-report?source=production` produit le même rapport à partir des requêtes réelles (30 au minimum). Une dérive confirmée déclenche le réentraînement : `dvc repro`, nouvelle version au Registry, redémarrage de l'API.

---

## 10. Reproduire le projet

Prérequis : Python 3.12+, Git, Docker Desktop (pour l'étape Docker), une connexion internet au premier lancement.

```powershell
# Installation (Windows PowerShell ; Mac/Linux : source venv/bin/activate et export ...)
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
git init
dvc init                                   # obligatoire : le zip ne contient pas .dvc/
$env:MLFLOW_ALLOW_FILE_STORE="true"        # à refaire dans chaque nouveau terminal

# 1. Pipeline : préparation + entraînement des 3 modèles + Registry
dvc repro

# 2. Suivi des expériences
mlflow ui --backend-store-uri ./mlruns     # http://localhost:5000

# 3. Vérification du modèle en production
python src/predict.py

# 4. API
uvicorn api.main:app --reload              # http://localhost:8000/docs

# 5. Tests (dans un second terminal, venv activé)
pytest -v

# 6. Dérive
python api/drift.py                        # Elevation + 300 m
python api/drift.py --magnitude 0          # témoin

# 7. Docker
docker compose up --build
```

---

## 11. Structure du dépôt

```
forest-covertype-mlops/
├── src/
│   ├── prepare.py          # chargement, échantillon et split stratifiés
│   ├── train.py            # 3 modèles, tracking MLflow, Registry
│   ├── predict.py          # test du modèle @production
│   └── explore.py          # graphiques d'exploration
├── api/
│   ├── main.py             # API FastAPI
│   ├── schemas.py          # contrat 12 champs → 54 colonnes
│   ├── model_loader.py     # chargement du modèle (Registry + repli local)
│   ├── drift.py            # rapport Evidently
│   └── __init__.py
├── tests/
│   ├── test_api.py         # 6 tests
│   
├── docs/
│   ├── images/             # figures du README
│   
├── data/                   # généré par DVC (raw/, processed/, plots/)
├── metrics/scores.json     # métriques 
├── mlruns/                 # runs et Registry MLflow
├── reports/                # rapports de dérive, log des prédictions
├── params.yaml             # paramètres et hyperparamètres
├── dvc.yaml                # pipeline prepare → train
├── dvc.lock                # empreintes exactes du dernier run
├── Dockerfile
├── docker-compose.yml
├── requirements.txt        # versions figées
├── pytest.ini
├── .gitignore
└── .dockerignore
```

---

## 12. Correspondance avec les critères du rendu

| Critère | Où le vérifier |
|---------|----------------|
| Dépôt Git propre : README clair, commits logiques, `.gitignore` correct | Ce README, `git log`, `.gitignore` |
| Pipeline DVC reproductible : `dvc repro` passe, données versionnées | `dvc.yaml`, `dvc.lock`, `params.yaml`, [section 4](#4-pipeline-de-données-dvc) |
| MLflow : au moins 3 runs comparés, meilleur modèle en production | `src/train.py`, `mlruns/`, [section 5](#5-entraînement-et-suivi-des-expériences-mlflow) |
| API FastAPI dockerisée : `/health` → 200, `/predict` cohérent | `api/`, `Dockerfile`, `tests/`, [sections 6 à 8](#6-api-de-prédiction-fastapi) |
| Rapport Evidently : dérive simulée visible via `/drift-report` | `api/drift.py`, `reports/`, [section 9](#9-monitoring-de-la-dérive-evidently) |

---

## 13. Limites et pistes d'amélioration

- **Échantillon de développement :** les résultats ci-dessus portent sur **100 000** lignes (80 000 pour l'entraînement, 20 000 pour le test), soit environ 17 % du dataset. Un run sur les 581 012 lignes (`sample_size: null` dans `params.yaml`) améliorerait probablement les modèles à base d'arbres, au prix d'un entraînement plus long et d'un modèle plus lourd.
- **Hyperparamètres fixés à la main :** une recherche (GridSearch, Optuna) loggée dans MLflow serait l'étape suivante.
- **Classes rares :** un run supplémentaire avec `class_weight="balanced"` permettrait de mesurer le gain sur les classes 4 et 5.
- **Réentraînement manuel :** la boucle dérive → `dvc repro` pourrait être automatisée (CI/CD, planification).
- **Stockage local :** un remote DVC (S3, Google Drive) et un serveur MLflow partagé faciliteraient le travail en équipe.
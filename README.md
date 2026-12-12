# Forest Covertype — projet MLOps

**Cours MLOps | MSc Data Management & AI for Business — INSEEC**
Équipe X : Prénom Nom · Prénom Nom · Prénom Nom · Prénom Nom

> Version de départ du README. Elle sera complétée au fil du projet (résultats, captures, commandes vérifiées).

---

## Le projet en 30 secondes

On prédit le **type de forêt** (7 classes) qui pousse sur une parcelle de 30 m × 30 m de la forêt nationale de Roosevelt (Colorado), à partir de mesures du terrain : altitude, pente, orientation, distances à l'eau, à la route et aux départs de feu, ombrage, zone protégée et type de sol.

Le but n'est pas seulement d'entraîner un modèle, mais de construire autour de lui un **pipeline MLOps complet** :

| Brique | Outil | Rôle |
|--------|-------|------|
| Versionner les données | **DVC** | Savoir sur quelles données chaque modèle a été entraîné |
| Suivre les expériences | **MLflow** | Comparer les runs et garder le meilleur modèle dans le Registry |
| Servir le modèle | **FastAPI** | Exposer une API REST `/predict` |
| Emballer | **Docker** | Faire tourner l'API partout de la même façon |
| Surveiller | **Evidently** | Détecter une dérive des données en production |

```
fetch_covtype → prepare.py → data/ (DVC) → train.py (MLflow) → Registry @production
                                                                      │
Client ──POST /predict──► API FastAPI (Docker) ◄── model_loader.py ───┘
                               │
                               └─► reports/predictions.csv → drift.py (Evidently) → rapport HTML
```

---

## Le dataset

**Forest Covertype** (`sklearn.datasets.fetch_covtype`) : **581 012 lignes**, **54 colonnes**, **7 classes**.

- **10 colonnes numériques** : `Elevation`, `Aspect`, `Slope`, `Horizontal_Distance_To_Hydrology`, `Vertical_Distance_To_Hydrology`, `Horizontal_Distance_To_Roadways`, `Hillshade_9am`, `Hillshade_Noon`, `Hillshade_3pm`, `Horizontal_Distance_To_Fire_Points`
- **4 colonnes binaires** `Wilderness_Area_0..3` : la zone protégée (one-hot)
- **40 colonnes binaires** `Soil_Type_0..39` : le type de sol (one-hot)
- **Cible** `Cover_Type` (1 à 7)

| Classe | Type de forêt | Part |
|--------|---------------|------|
| 1 | Épicéa / sapin (Spruce/Fir) | 36,5 % |
| 2 | Pin tordu (Lodgepole Pine) | 48,8 % |
| 3 | Pin ponderosa | 6,2 % |
| 4 | Peuplier / saule (Cottonwood/Willow) | 0,5 % |
| 5 | Tremble (Aspen) | 1,6 % |
| 6 | Douglas (Douglas-fir) | 3,0 % |
| 7 | Krummholz | 3,5 % |

Les classes sont très déséquilibrées : on utilise un **split stratifié** et on choisit le meilleur modèle sur le **F1 macro**.

---

## Structure du projet

```
forest-covertype-mlops/
├── data/
│   ├── raw/covtype.csv          # dataset brut (géré par DVC)
│   ├── processed/               # X_train, X_test, y_train, y_test (gérés par DVC)
│   └── plots/                   # graphiques d'exploration
├── src/
│   ├── explore.py               # exploration (classes, altitude par classe…)
│   ├── prepare.py               # chargement, échantillonnage, split stratifié
│   ├── train.py                 # 3 modèles + tracking MLflow + Registry
│   └── predict.py               # test du modèle @production
├── api/
│   ├── main.py                  # API FastAPI
│   ├── schemas.py               # schéma Pydantic + conversion 12 champs → 54 colonnes
│   ├── model_loader.py          # chargement du modèle depuis MLflow
│   └── drift.py                 # rapport de dérive Evidently
├── tests/
│   └── test_api.py              # tests pytest
├── metrics/scores.json          # métriques du meilleur modèle (DVC)
├── reports/                     # rapports HTML + log des prédictions
├── mlruns/                      # MLflow (runs + Registry)
├── params.yaml                  # paramètres et hyperparamètres
├── dvc.yaml                     # pipeline DVC : prepare → train
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone <url-du-depot>
cd forest-covertype-mlops

python -m venv venv
source venv/bin/activate          # Mac/Linux
venv\Scripts\activate             # Windows

pip install -r requirements.txt
dvc pull                          # récupère les données versionnées
```

> Au premier lancement de `prepare.py`, `fetch_covtype` télécharge le dataset (connexion internet nécessaire une fois).

---

## Utilisation

### 1. Préparer les données et entraîner

```bash
dvc repro            # prepare → train (ne relance que ce qui a changé)
mlflow ui            # http://localhost:5000
```

Dans l'UI MLflow : comparer les runs, puis poser l'alias **`production`** sur la meilleure version de `ForestCoverModel`.

```bash
python src/predict.py    # vérifie que le modèle @production répond
```

### 2. Lancer l'API

```bash
uvicorn api.main:app --reload
```

Swagger : **http://localhost:8000/docs**

Exemple de requête :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Elevation": 2596, "Aspect": 51, "Slope": 3,
       "Horizontal_Distance_To_Hydrology": 258, "Vertical_Distance_To_Hydrology": 0,
       "Horizontal_Distance_To_Roadways": 510, "Hillshade_9am": 221,
       "Hillshade_Noon": 232, "Hillshade_3pm": 148,
       "Horizontal_Distance_To_Fire_Points": 6279,
       "wilderness_area": 1, "soil_type": 29}'
```

L'API reçoit 12 champs lisibles (`wilderness_area` de 1 à 4, `soil_type` de 1 à 40) et reconstruit elle-même les 54 colonnes attendues par le modèle.

### 3. Tests

```bash
pytest -v
```

### 4. Docker

```bash
docker compose up --build
```

### 5. Dérive des données

```bash
python api/drift.py                  # dérive simulée : Elevation + 300 m
python api/drift.py --magnitude 0    # cas témoin, sans dérive
```

Le rapport est aussi disponible sur **http://localhost:8000/drift-report**.

---

## Endpoints

| Méthode | Route | Rôle |
|---------|-------|------|
| GET | `/health` | État de l'API et version du modèle |
| POST | `/predict` | Type de forêt prédit pour une parcelle |
| POST | `/predict/batch` | Prédictions pour une liste de parcelles |
| GET | `/drift-report` | Rapport Evidently (HTML) |
| GET | `/docs` | Swagger UI |

---

## Modèles

| Modèle | Accuracy | F1 macro |
|--------|----------|----------|
| Régression logistique | à remplir | à remplir |
| Random Forest | à remplir | à remplir |
| HistGradientBoosting | à remplir | à remplir |

Modèle en production : **à remplir**

---

## Avancement

- [ ] Dépôt Git + structure
- [ ] Exploration des données
- [ ] Pipeline DVC (prepare → train)
- [ ] 3 runs MLflow + meilleur modèle en production
- [ ] API FastAPI + tests
- [ ] Image Docker
- [ ] Rapport de dérive Evidently
- [ ] README final + ZIP `201126_MLO_team_X`

---

## Équipe

| Membre | Rôle |
|--------|------|
| Prénom Nom | à définir |
| Prénom Nom | à définir |
| Prénom Nom | à définir |
| Prénom Nom | à définir |
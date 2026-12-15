# Forest Covertype — projet MLOps (Groupe 1)

**Cours MLOps · MSc Data Management & AI for Business — INSEEC**

Ce README explique comment **installer et faire tourner le projet sur ta machine** à partir du zip.
Suis les étapes dans l'ordre : chaque étape a un « c'est bon quand… » pour vérifier avant de passer à la suite.

> Les commandes sont données pour **Windows (PowerShell)**. Les équivalents Mac/Linux sont indiqués quand ils diffèrent.

---

## Le projet en 30 secondes

On prédit le **type de forêt** (7 classes) d'une parcelle de 30 m × 30 m à partir de mesures du terrain (altitude, pente, distances à l'eau, à la route, type de sol…). Autour du modèle, on construit un pipeline MLOps complet :

| Étape | Outil | Fichiers |
|-------|-------|----------|
| Versionner les données et le pipeline | **DVC** | `dvc.yaml`, `params.yaml`, `src/prepare.py` |
| Entraîner et comparer 3 modèles | **MLflow** | `src/train.py`, dossier `mlruns/` |
| Servir le meilleur modèle | **FastAPI** | `api/main.py`, `api/schemas.py`, `api/model_loader.py` |
| Tester l'API | **pytest** | `tests/test_api.py`, `pytest.ini` |
| Emballer l'API | **Docker** | `Dockerfile`, `docker-compose.yml` |
| Surveiller la dérive des données | **Evidently** | `api/drift.py` |

```
params.yaml ─► prepare.py ─► data/ (DVC) ─► train.py ─► MLflow : 3 runs ─► ForestCoverModel@production
                                                                                    │
           navigateur / Swagger ──POST /predict──► API FastAPI ◄── chargé au démarrage ┘
                                                        │
                                                        └─► reports/predictions.csv ─► drift.py (Evidently)
```

---

## Prérequis

- **Python 3.12 ou 3.13**
- **Git** (DVC en a besoin)
- **Internet** au premier lancement (téléchargement du dataset, environ 11 Mo)
- **Docker Desktop**, seulement pour l'étape 8

---

## Installation (à faire une seule fois)

### 1. Ouvrir un terminal à la racine du projet

Dézippe le projet, puis ouvre PowerShell **dans le dossier qui contient `params.yaml`**.

### 2. Créer et activer l'environnement virtuel

```powershell
python -m venv venv
venv\Scripts\activate
```
Mac/Linux : `python3 -m venv venv` puis `source venv/bin/activate`

✅ C'est bon quand la ligne du terminal commence par `(venv)`.

> Si PowerShell refuse d'activer le venv (« l'exécution de scripts est désactivée ») :
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, puis relance `venv\Scripts\activate`.

### 3. Installer les dépendances

```powershell
pip install -r requirements.txt
```
Un seul fichier pour tout le projet (entraînement, API, tests, DVC). Ça prend quelques minutes.

### 4. Initialiser Git et DVC ⚠️ obligatoire

Le zip ne contient pas le dossier `.dvc/` : **sans `dvc init`, la commande `dvc repro` ne fonctionne pas.**
DVC a besoin d'un dépôt Git, donc on initialise les deux :

```powershell
git init
dvc init
git add .
git commit -m "init projet"
```

✅ C'est bon quand un dossier `.dvc/` est apparu à la racine.

> Si vous travaillez à partir du dépôt Git commun (et pas du zip), le `git init` n'est pas nécessaire : faites seulement `dvc init` s'il n'y a pas déjà de dossier `.dvc/`.

### 5. Autoriser MLflow à utiliser le dossier `mlruns/` ⚠️ Windows

MLflow 3 refuse par défaut de stocker ses runs dans un dossier local. À faire **dans chaque nouveau terminal** :

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
```
Mac/Linux : `export MLFLOW_ALLOW_FILE_STORE=true`

(`train.py` et `predict.py` le font tout seuls, mais `mlflow ui` en a besoin.)

---

## Faire tourner le projet

À chaque nouvelle session : ouvre un terminal à la racine, puis `venv\Scripts\activate` et `$env:MLFLOW_ALLOW_FILE_STORE="true"`.

### Étape 1 — Préparer les données et entraîner les modèles

```powershell
dvc repro
```
Ce que ça fait :
1. `prepare.py` télécharge le dataset, tire un échantillon de 100 000 lignes et fait le split train/test → `data/`
2. `train.py` entraîne **3 modèles** (régression logistique, Random Forest, HistGradientBoosting), les logue dans MLflow, écrit `metrics/scores.json`, enregistre le meilleur (F1 macro) sous le nom **`ForestCoverModel`** et lui pose l'alias **`production`**.

✅ C'est bon quand le terminal affiche le tableau des 3 modèles puis `Alias 'production' → version N`.

> `dvc repro` ne relance que ce qui a changé. Le relancer sans rien modifier ne refait rien : c'est normal.

### Étape 2 — Voir les runs dans MLflow

```powershell
mlflow ui --backend-store-uri ./mlruns
```
Ouvre **http://localhost:5000** → expérience `forest_covertype` (les 3 runs, leurs métriques, la matrice de confusion dans *Artifacts*), et onglet **Models** → `ForestCoverModel`.

⚠️ Sans `--backend-store-uri ./mlruns`, l'interface s'ouvre **vide**.
Arrêter avec `Ctrl + C` pour récupérer le terminal (ou utiliser un deuxième terminal).

### Étape 3 — Tester le modèle en ligne de commande

```powershell
python src/predict.py
```
✅ C'est bon quand il affiche une classe entre 1 et 7 et les 7 probabilités.

### Étape 4 (optionnelle) — Explorer les données

```powershell
python src/explore.py
```
Graphiques dans `data/plots/` : répartition des classes, altitude par classe, corrélations.

### Étape 5 — Lancer l'API

```powershell
uvicorn api.main:app --reload
```
Ouvre **http://localhost:8000/docs** (Swagger) → `POST /predict` → *Try it out* → *Execute* (un exemple est déjà rempli).

✅ C'est bon quand **http://localhost:8000/health** renvoie `"model_loaded": true`.

Les endpoints :

| Méthode | Route | Rôle |
|---------|-------|------|
| GET | `/health` | État de l'API et version du modèle |
| POST | `/predict` | Type de forêt pour une parcelle (12 champs) |
| POST | `/predict/batch` | Pareil pour une liste de parcelles (1000 max) |
| GET | `/drift-report` | Rapport de dérive Evidently (HTML) |
| GET | `/docs` | Swagger |

L'API reçoit **12 champs lisibles** (`wilderness_area` de 1 à 4, `soil_type` de 1 à 40) et reconstruit elle-même les 54 colonnes attendues par le modèle.

### Étape 6 — Lancer les tests

Dans un **deuxième terminal** (venv activé), pas besoin que l'API tourne :

```powershell
pytest -v
```
✅ C'est bon quand les **6 tests** sont verts.

⚠️ Il faut avoir fait l'étape 1 avant (les tests chargent le vrai modèle) et le fichier `pytest.ini` doit être à la racine.

### Étape 7 — Détecter la dérive des données

```powershell
python api/drift.py                  # dérive simulée : altitude + 300 m
python api/drift.py --magnitude 0    # cas témoin : aucune dérive
```
✅ Avec +300 m, seule `Elevation` doit sortir en dérive ; avec 0, aucune colonne.
Le rapport HTML est dans `reports/` (à ouvrir dans un navigateur).

Depuis l'API : **http://localhost:8000/drift-report**.
Après au moins 30 appels à `/predict` : **http://localhost:8000/drift-report?source=production** compare les vraies requêtes aux données d'entraînement.

### Étape 8 — Docker

Docker Desktop doit être lancé, et l'étape 1 faite (l'image embarque `mlruns/`).

```powershell
docker compose up --build
```
✅ C'est bon quand **http://localhost:8000/health** répond depuis le conteneur.
Arrêter avec `Ctrl + C`, puis `docker compose down`.

---

## Changer les paramètres et réentraîner

Tout se règle dans **`params.yaml`** :

| Paramètre | Effet |
|-----------|-------|
| `data.sample_size` | `100000` pour aller vite ; `null` pour les 581 012 lignes (run final, plus long) |
| `random_forest.n_estimators`, `max_depth` | Moins d'arbres / moins profond = plus rapide et modèle plus léger |
| `selection.metric` | Métrique utilisée pour choisir le modèle enregistré (`f1_macro` par défaut) |
| `registry.auto_promote` | `false` pour poser l'alias `production` à la main dans l'UI MLflow |

Puis :
```powershell
dvc repro                # ne relance que les étapes concernées
dvc metrics show         # scores du meilleur modèle
dvc params diff          # ce qui a changé dans params.yaml
```
Chaque `dvc repro` qui réentraîne crée une **nouvelle version** de `ForestCoverModel` et y déplace l'alias `production`. Si l'API tourne, redémarre-la pour qu'elle charge la nouvelle version.

---

## Structure du projet

```
forest-covertype-mlops/
├── data/                  # créé par dvc repro (raw/, processed/, plots/)
├── src/
│   ├── prepare.py         # chargement, échantillon, split stratifié
│   ├── train.py           # 3 modèles + MLflow + Registry
│   ├── predict.py         # test du modèle @production
│   └── explore.py         # graphiques d'exploration
├── api/
│   ├── main.py            # API FastAPI
│   ├── schemas.py         # contrat des 12 champs → 54 colonnes
│   ├── model_loader.py    # chargement du modèle depuis MLflow
│   ├── drift.py           # rapport Evidently
│   └── __init__.py        # fichier vide, mais nécessaire
├── tests/
│   ├── test_api.py        # 6 tests
│   └── conftest.py
├── metrics/scores.json    # créé par train.py
├── mlruns/                # créé par train.py (runs + modèles)
├── reports/               # rapports de dérive + log des prédictions
├── params.yaml            # tous les réglages
├── dvc.yaml               # pipeline prepare → train
├── pytest.ini
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
└── .dockerignore
```

---

## Problèmes fréquents

| Message | Cause | Solution |
|---------|-------|----------|
| `pytest` / `dvc` / `mlflow` : « n'est pas reconnu » | venv pas activé | `venv\Scripts\activate` |
| `ERROR: you are not inside of a DVC repository` | `dvc init` pas fait | Étape 4 de l'installation |
| `dvc init` : « not a git repository » | pas de dépôt Git | `git init` puis `dvc init` |
| MLflow refuse de démarrer ou parle de *file store* | variable manquante | `$env:MLFLOW_ALLOW_FILE_STORE="true"` |
| L'UI MLflow est vide | mauvais dossier de suivi | `mlflow ui --backend-store-uri ./mlruns` |
| `ModuleNotFoundError: No module named 'api'` | `pytest.ini` absent, ou lancé hors de la racine | vérifier `pytest.ini` à la racine, ou `python -m pytest -v` |
| `/health` → `"model_loaded": false` | pas de modèle `production` | relancer `dvc repro` (étape 1) |
| Erreur de téléchargement à l'étape 1 | pas d'internet | se connecter, relancer `dvc repro` |
| L'entraînement est très long | trop de lignes | baisser `data.sample_size` dans `params.yaml` |
| `address already in use` (5000 ou 8000) | port déjà pris | fermer l'autre terminal, ou `--port 5001` / `--port 8001` |

---

## Résultats

| Modèle | Accuracy | F1 macro |
|--------|----------|----------|
| Régression logistique | à remplir | à remplir |
| Random Forest | à remplir | à remplir |
| HistGradientBoosting | à remplir | à remplir |

Modèle en production : **à remplir**

---

## Équipe — Groupe 1

| Membre | Rôle |
|--------|------|
| Prénom Nom | à définir |
| Prénom Nom | à définir |
| Prénom Nom | à définir |
| Prénom Nom | à définir |
# LightShift-PatchCore

LightShift-PatchCore est un service de détection d'anomalies industrielles basé sur PatchCore et ResNet Wide 50-2. Il compare les caractéristiques visuelles d'une image avec des banques de souvenirs précalibrées, puis calcule un score d'anomalie adapté aux variations d'éclairage.

Le projet fournit :

- une API FastAPI pour l'inférence, la calibration et les métriques ;
- une interface Streamlit pour comparer plusieurs modèles et suivre la dérive des scores ;
- MLflow pour suivre les bundles de modèles et les résultats d'évaluation ;
- des outils Docker Compose pour lancer l'ensemble de la pile ;
- des tests unitaires pour les stratégies de calibration et d'adaptation.

## Fonctionnalités

- Détection d'anomalies avec WideResNet-50-2 et features des couches 2 et 3.
- Supports par catégorie : `bottle`, `wood`, `tile`, `fruit_jelly` et `vial`.
- Plusieurs méthodes de décision : `vanilla`, `b1+b3`, `b2a+b3`, `b3_only`, etc.
- Calibration conforme locale à partir d'images normales supplémentaires.
- Calcul du score, du seuil, de la prédiction, de la latence et du périphérique utilisé.
- Tableau de bord interactif pour comparer un modèle de référence à un modèle proposé.
- Exposition Swagger/OpenAPI sur `/docs`.

## Architecture

```text
Utilisateur / curl / Streamlit
             |
             v
      API FastAPI :8000
             |
             +--> Bundles PatchCore (.pt)
             +--> Seuils (thresholds_manifest.json)
             |
             v
WideResNet-50-2 + banque mémoire

Interface Streamlit :8501 --> API FastAPI
MLflow :5050             <-- log_experiments.py
```

Le conteneur API charge les fichiers `*.pt` présents dans `artifacts/`, puis associe chaque bundle à sa catégorie ou à son nom de fichier. Les seuils sont lus depuis `artifacts/thresholds_manifest.json`.

## Prérequis

- Docker Desktop avec Docker Compose.
- Un espace disque suffisant pour les images PyTorch et les poids.
- Pour une utilisation locale sans Docker : Python 3.11.

## Lancement avec Docker Compose

Depuis la racine du projet :

```powershell
docker compose up -d --build
docker compose ps
```

Les services disponibles sont :

| Service | Adresse | Description |
|---|---|---|
| API | http://localhost:8000 | Inference FastAPI |
| Swagger | http://localhost:8000/docs | Documentation interactive |
| Interface | http://localhost:8501 | Tableau de bord Streamlit |
| MLflow | http://localhost:5050 | Suivi des expériences |

Pour arrêter la pile :

```powershell
docker compose down
```

`down` conserve les volumes Docker nommés contenant le cache Torch et les données MLflow. Pour arrêter les conteneurs sans supprimer ces volumes :

```powershell
docker compose stop
```

## Préparation des artefacts

Placez les bundles de modèles exportés dans `artifacts/` :

```text
artifacts/
├── thresholds_manifest.json
├── bottle_model_weights.pt
├── wood_model_weights.pt
└── ...
```

Chaque fichier `.pt` doit être un dictionnaire contenant au minimum :

- `category` : catégorie du modèle ;
- `memory_bank` : banque mémoire de type tensor, ou
- `vanilla_memory_bank` ou `b1_memory_bank` : banque mémoire alternative ;
- facultativement `thresholds` : dictionnaire des seuils associés.

Le fichier `thresholds_manifest.json` doit associer chaque catégorie à ses méthodes et seuils :

```json
{
  "wood": {
    "vanilla": 14.931344985961914,
    "b1+b3": 13.69483470916748
  }
}
```

Après l'ajout ou la modification d'un artefact, reconstruire/recréer les conteneurs :

```powershell
docker compose up -d --build
```

## Vérification rapide

### État de l'API

```powershell
curl.exe -s http://localhost:8000/health
```

La réponse indique les catégories chargées, les périphériques disponibles et les clés de modèles disponibles.

### Prédiction

```powershell
curl.exe -X POST "http://localhost:8000/predict?model_key=wood&method=b1%2Bb3" `
  -F "file=@test_sample.png"
```

Le résultat contient notamment :

- `anomaly_score` : score de distance calculé ;
- `threshold` : seuil de décision ;
- `is_anomaly` : anomalie détectée ou non ;
- `latency_ms` : temps d'inférence ;
- `device` : `cpu` ou `cuda` ;
- `memory_bank_rows` et `memory_bank_dim` : dimensions de la banque mémoire.

Plusieurs clés peuvent être utilisées pour `model_key`, selon les artefacts chargés. Le moyen le plus fiable est de consulter `GET /health`.

### Calibration conforme

Fournissez plusieurs images normales représentatives du nouvel environnement lumineux :

```powershell
curl.exe -X POST "http://localhost:8000/calibrate?model_key=wood&method=b1%2Bb3&alpha=0.05" `
  -F "files=@normal_1.png" `
  -F "files=@normal_2.png" `
  -F "files=@normal_3.png"
```

`alpha` représente le taux cible de faux positifs. Plus il est petit, plus le seuil devient élevé. La calibration modifie le seuil en mémoire pour le processus API courant.

### Métriques du service

```powershell
curl.exe -s http://localhost:8000/metrics
```

Les compteurs sont cumulés depuis le démarrage du conteneur API.

## Utiliser l'interface Streamlit

Ouvrez http://localhost:8501 puis :

1. choisissez une condition d'éclairage ;
2. sélectionnez un modèle de référence ;
3. sélectionnez un modèle proposé ;
4. choisissez une méthode de seuil ;
5. chargez une image PNG ou JPEG ;
6. lancez l'évaluation côte à côte.

L'interface affiche les scores, seuils, états d'anomalie, latences et l'historique de dérive.

## Suivi MLflow

Ouvrez http://localhost:5050 pour consulter les expériences.

Depuis PowerShell, exécutez le journal d'artefacts dans le conteneur API :

```powershell
Get-Content .\log_experiments.py | docker compose exec -T `
  -e MLFLOW_TRACKING_URI=http://mlflow:5050 `
  -e ARTIFACTS_DIR=/app/artifacts `
  lightshift-api python -
```

Le script `log_experiments.py` journalise :

- les propriétés des bundles `.pt` ;
- les lignes et dimensions des banques mémoire ;
- les seuils par méthode ;
- le manifeste de seuils ;
- les tableaux CSV d'évaluation placés dans `artifacts/` ou à la racine du projet.

L'expérience créée par défaut se nomme `LightShift-PatchCore-Pilot-and-External`.

## Installation locale sans Docker

Créez un environnement Python 3.11 :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r ui\requirements.txt
```

Définissez le dossier d'artefacts et lancez l'API :

```powershell
$env:ARTIFACTS_DIR="$PWD\artifacts"
uvicorn app:app --host 0.0.0.0 --port 8000
```

Dans un deuxième terminal :

```powershell
$env:API_URL="http://localhost:8000"
streamlit run ui\app.py --server.port 8501
```

## Tests

Dans Docker :

```powershell
docker compose exec -T lightshift-api pytest -v tests
```

En local :

```powershell
pip install pytest numpy torch fastapi pillow
pytest -v tests
python -m py_compile app.py log_experiments.py ui\app.py
```

La suite couvre notamment :

- les métriques de ranking et de calibration ;
- l'alignement des statistiques B2 ;
- la couverture empirique des seuils conformes B3.

## Structure du projet

```text
.
├── app.py                  # API FastAPI et runtime PatchCore
├── artifacts/              # Bundles .pt et manifeste des seuils
├── docker-compose.yml      # API, interface et MLflow
├── Dockerfile              # Image FastAPI
├── log_experiments.py      # Export des artefacts vers MLflow
├── requirements.txt        # Dépendances API
├── test_sample.png         # Image d'exemple
├── tests/test_lightshift.py
├── ui/
│   ├── app.py
│   ├── Dockerfile
│   └── requirements.txt
├── USAGE_GUIDE.md          # Guide d'utilisation détaillé
└── REPRODUCIBILITY.md      # Procédure de reproduction
```

## Dépannage

### Aucun modèle chargé

- vérifiez que des fichiers `.pt` sont présents dans `artifacts/` ;
- vérifiez que chaque bundle contient `category` et une clé de banque mémoire ;
- recréez l'API avec `docker compose up -d --build`.

### Le premier démarrage est lent

La première utilisation télécharge les poids pré-entraînés WideResNet-50-2. Docker conserve ces poids dans le volume nommé `torch_hub_cache`.

### GPU non détecté

La version actuelle détecte automatiquement CUDA via PyTorch. Sinon, l'inférence utilise automatiquement le CPU.

### L'interface ne joint pas l'API

Dans Docker, `API_URL` vaut déjà `http://lightshift-api:8000`. En dehors de Docker Compose, lancez Streamlit avec `API_URL=http://localhost:8000`.

## Documentation associée

- [Guide d'utilisation](USAGE_GUIDE.md)
- [Guide de reproductibilité](REPRODUCIBILITY.md)

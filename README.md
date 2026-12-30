# TENA AI

Système d'aide à l'analyse de la fiabilité d'informations potentiellement trompeuses dans le contexte de Madagascar.

> Les résultats sont des estimations algorithmiques et ne constituent pas une vérification factuelle ni une détermination de la vérité.

## Démarrage rapide

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.api.main:app --reload
```

L'API est disponible sur `http://127.0.0.1:8000` et sa documentation sur `/docs`.

## Docker (API et interface)

Copiez d'abord le checkpoint XLM-RoBERTa déjà entraîné dans
`models/xlm_roberta/best_model` (ou configurez `MODEL_HOST_PATH` dans `.env`).
Le modèle est monté en lecture seule dans le conteneur API et n'est pas intégré
à Git ni aux images Docker.

```powershell
Copy-Item .env.example .env
docker compose up --build
```

L'interface Streamlit est disponible sur `http://127.0.0.1:8501`. L'API est
accessible localement sur `http://127.0.0.1:8000` et son état de disponibilité
sur `/ready`. Le conteneur API reste non prêt tant que le checkpoint monté
n'existe pas ou ne contient pas un modèle valide. L'interface démarre tout de
même pour afficher explicitement les erreurs de l'API.

Pour arrêter les services :

```powershell
docker compose down
```

Les variables de ports, d'adresse de bind et de chemin du modèle sont
documentées dans [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

Le déploiement Render (API et interface séparées) est décrit dans
[docs/RENDER.md](docs/RENDER.md). Il utilise un pipeline TF-IDF compact entraîné
sur X-FACT ; le checkpoint XLM-RoBERTa original reste inchangé.

## Structure

- `app/api/` : application FastAPI et routes HTTP
- `app/core/` : configuration et journalisation
- `app/ml/` : prétraitement, entraînement, évaluation et inférence
- `app/database/` : modèles et accès aux données
- `app/schemas/` : schémas Pydantic
- `frontend/` : interface Streamlit
- `data/` : données brutes, traitées et externes
- `models/` : artefacts de modèles entraînés
- `tests/` : tests unitaires et d'intégration
- `scripts/` : scripts d'exécution

## Développement

```powershell
ruff check .
black --check .
pytest
```

Les données et modèles réels seront ajoutés dans les phases suivantes avec leur provenance documentée.

## Validation des données

Le dataset synthétique de test peut être contrôlé avec :

```powershell
python -m scripts.validate_dataset data/raw/demo_dataset.csv
```

La commande affiche un rapport JSON et retourne un code différent de zéro si
des lignes invalides sont détectées.

## Baseline ML

La baseline technique TF-IDF + Logistic Regression se lance avec :

```powershell
python -m scripts.train_baseline
```

Elle utilise une copie des lignes valides du dataset, conserve les jeux de
validation et de test séparés, puis sauvegarde le pipeline complet dans
`models/` avec ses métadonnées. Le dataset de démonstration est trop petit
pour produire des performances représentatives ; les métriques affichées sont
uniquement techniques.

La comparaison Linear SVM se lance avec :

```powershell
python -m scripts.train_linear_svm
```

Le SVM utilise `decision_function()` et ne présente pas de probabilités. Sa
configuration est sélectionnée sur `dev`; `test` et `fr_zeroshot` restent
réservés aux évaluations finales et complémentaires.

La préparation XLM-RoBERTa est documentée dans
[`docs/XLM_ROBERTA.md`](docs/XLM_ROBERTA.md). Elle n'est pas installée ni
exécutée dans l'environnement local actuel.

## Test d'inférence locale

Après avoir généré le modèle avec la commande précédente, lancez le mode
interactif :

```powershell
python -m scripts.predict
```

Le programme demande un titre et un texte. Des exemples synthétiques sont
disponibles avec `python -m scripts.predict --example`.

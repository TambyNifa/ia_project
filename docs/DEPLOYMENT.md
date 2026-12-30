# Déploiement de TENA AI

## Cible prise en charge

La configuration fournie cible une VM Linux disposant de Docker Engine et du
plugin Docker Compose. L'API FastAPI et l'interface Streamlit sont deux services
séparés. Le frontend contacte l'API sur le réseau privé Compose ; seul le port
du frontend doit être publié par un reverse proxy HTTPS en production.

Le déploiement n'inclut pas de fournisseur cloud, de téléchargement de modèle,
ni de gestionnaire d'artefacts spécifique. Le checkpoint entraîné doit être
transféré séparément sur le serveur et monté dans le conteneur API en lecture
seule.

## Préparer le serveur

1. Installer Docker Engine et le plugin Docker Compose sur la VM.
2. Déployer le code source, sans ajouter le checkpoint au dépôt Git.
3. Copier le répertoire complet `best_model` vers un emplacement persistant,
   par exemple `/srv/tena-ai/models/xlm_roberta/best_model`.
4. Vérifier que cet emplacement contient le tokenizer et la configuration du
   modèle, ainsi que les poids entraînés.
5. Créer le fichier `.env` depuis `.env.example`, puis régler au minimum :

```dotenv
ENVIRONMENT=production
LOG_LEVEL=INFO
MODEL_HOST_PATH=/srv/tena-ai/models/xlm_roberta/best_model
XLM_ROBERTA_MODEL_VERSION=xlm_roberta_v1
XLM_ROBERTA_MAX_LENGTH=256
API_BIND_ADDRESS=127.0.0.1
API_PORT=8000
FRONTEND_BIND_ADDRESS=127.0.0.1
STREAMLIT_PORT=8501
```

`MODEL_HOST_PATH` est un chemin sur l'hôte. Il est monté à
`/models/best_model` dans le conteneur API, en lecture seule. Le chemin
`XLM_ROBERTA_MODEL_PATH` du service est fixé à ce point de montage. Ne publiez
pas les ports 8000 ou 8501 directement sur Internet ; configurez le reverse
proxy HTTPS pour transmettre le trafic vers `127.0.0.1:8501`.

## Lancer et vérifier

Depuis le dossier du projet sur le serveur :

```bash
docker compose up --build -d
docker compose ps
docker compose logs --tail=100 api frontend
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/ready
```

`/health` indique que le processus API répond. `/ready` n'est sain qu'après le
chargement du modèle local ; le contrôle de santé du conteneur API utilise cette
route. En cas de checkpoint absent ou invalide, l'API reste non prête et
`/predict` renvoie une erreur au lieu d'une prédiction de remplacement.

Le frontend est joignable sur `127.0.0.1:8501` depuis le reverse proxy. Pour
consulter les journaux en direct et arrêter les services :

```bash
docker compose logs -f api frontend
docker compose down
```

## Exécution sans Compose

Pour déployer les images séparément, fournir au conteneur API les variables
`XLM_ROBERTA_MODEL_PATH`, `XLM_ROBERTA_MODEL_VERSION` et
`XLM_ROBERTA_MAX_LENGTH`, puis monter le checkpoint au chemin configuré.
Fournir au conteneur Streamlit `API_BASE_URL` avec l'adresse interne du service
API. Le endpoint `/ready` doit être utilisé comme probe de readiness ; `/health`
ne vérifie que la disponibilité du processus.

La configuration Docker n'a pas été construite ni exécutée dans cet
environnement, car aucun moteur Docker ou compatible n'y est installé.

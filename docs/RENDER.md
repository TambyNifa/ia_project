# Déploiement Render

Le Blueprint [`render.yaml`](../render.yaml) crée deux Web Services distincts :
`tena-ai-api` et `tena-ai-frontend`. Les deux sont configurés sur le plan Free.

## Limite mémoire connue

Le plan Free Render fournit 512 Mo de RAM, tandis que le fichier de poids actuel
fait environ 1,1 Go. L'inférence est donc désactivée par défaut par
`ENABLE_MODEL_INFERENCE=false` : l'API et l'interface peuvent démarrer, mais
`/ready` et `/predict` indiquent que le modèle n'est pas disponible. Cela évite
de faire télécharger le checkpoint puis de faire arrêter le processus par manque
de mémoire. Après optimisation ou choix d'un plan mémoire supérieure, activez
l'inférence en réglant `ENABLE_MODEL_INFERENCE=true`.

## Préparation

1. Poussez le dépôt du projet sur GitHub et connectez-le à Render.
2. Dans Render, créez un **Blueprint** à partir de ce dépôt ; Render détectera
   `render.yaml` et proposera les deux services.
3. Pour `tena-ai-api`, renseignez `HF_MODEL_REPO_ID` avec l'identifiant privé
   `owner/repo` et `HF_MODEL_REVISION` avec le commit ou tag du checkpoint.
   Ajoutez `HF_TOKEN` comme variable secrète, avec un droit de lecture sur le
   dépôt modèle.
4. Pour `tena-ai-frontend`, renseignez `API_BASE_URL` avec l'URL HTTPS publique
   du service API (par exemple `https://tena-ai-api.onrender.com`). Les
   services Render Free ne peuvent pas recevoir de trafic privé interne ; le
   frontend appelle donc l'URL HTTPS du backend.
5. Déclenchez le déploiement et vérifiez les journaux des deux services.

Le code de l'API télécharge le snapshot demandé à partir du dépôt privé au
démarrage lorsque `HF_MODEL_REPO_ID` est renseigné et
`ENABLE_MODEL_INFERENCE=true`. `HF_TOKEN` n'est jamais placé dans le dépôt.
Render Free ayant un système de fichiers éphémère, le snapshot sera
retéléchargé après un redémarrage ou une mise en veille.

## Vérification

- `https://<api>.onrender.com/health` doit répondre `200` si le processus API
  tourne.
- `https://<api>.onrender.com/ready` répond `503` tant que l'inférence est
  désactivée ou que le checkpoint ne peut pas être chargé.
- Le frontend Streamlit doit être accessible à l'URL Render du service frontend.

Le service gratuit s'endort après 15 minutes sans trafic et son redémarrage peut
prendre environ une minute. Ces limites, ainsi que la limite mémoire, en font
une configuration de démonstration et non de production.

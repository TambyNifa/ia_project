# Déploiement Render

Le Blueprint [`render.yaml`](../render.yaml) crée deux Web Services distincts :
`tena-ai-api` et `tena-ai-frontend`. Les deux sont configurés sur le plan Free.

L'API Render utilise le modèle léger TF-IDF, pas le checkpoint XLM-RoBERTa de
1,1 Go. Le fichier du pipeline entraîné fait environ 230 Ko et les dépendances
Render n'installent ni PyTorch ni Transformers. Le checkpoint XLM-RoBERTa
original reste intact et peut toujours servir aux déploiements disposant de
plus de mémoire.

## Entraîner et publier l'artefact léger

Les données X-FACT importées et les modèles générés sont ignorés par Git. Pour
reproduire l'entraînement :

```powershell
python -m scripts.import_x_fact
python -m scripts.train_x_fact_baseline
```

Le pipeline sauvegardé est `models/tena_ai_x_fact_v1.joblib` (environ 230 Ko) ;
les métriques et limites sont dans `models/tena_ai_x_fact_v1_metadata.json`.
Crée un **nouveau dépôt modèle privé Hugging Face** et téléverse ces deux
fichiers à sa racine. Ne remplace pas le dépôt qui contient le checkpoint
XLM-RoBERTa. Le dépôt doit contenir uniquement des artefacts de confiance, car
joblib utilise un format de sérialisation Python.

Le candidat a obtenu un Macro F1 de 0,717 sur le test X-FACT (2 315 exemples)
et de 0,283 sur le split français zero-shot (94 exemples). Le français est
absent de l'entraînement et le malgache est absent du dataset : ces résultats
ne valident donc pas une utilisation pour Madagascar. Les scores ne sont pas
une vérification factuelle et ne sont pas présentés comme des probabilités
calibrées.

## Préparation

1. Poussez le dépôt du projet sur GitHub. Pour le déploiement actuel, le
   Blueprint Render utilise le dépôt public
   `https://github.com/TambyNifa/ia_project`, branche `modif`. Une URL de dépôt
   public ne permet pas les déploiements automatiques : après chaque push,
   lancez **Manual sync** depuis le Blueprint. Pour automatiser les prochains
   déploiements, connectez à Render le compte GitHub ayant accès au dépôt.
2. Lors de la création du Blueprint, sélectionnez le dépôt et la branche qui
   contiennent `render.yaml` ; Render proposera les deux services.
3. Pour `tena-ai-api`, configurez `HF_TOKEN` comme variable secrète avec un
   droit de lecture sur le dépôt privé
   `Toky66/tena-ai-xfact-tfidf-v1`. Le dépôt et sa révision sont déjà renseignés
   dans `render.yaml`.
4. Pour `tena-ai-frontend`, renseignez `API_BASE_URL` avec l'URL HTTPS publique
   du service API (par exemple `https://tena-ai-api.onrender.com`). Les
   services Render Free ne peuvent pas recevoir de trafic privé interne ; le
   frontend appelle donc l'URL HTTPS du backend.
5. Lancez **Manual sync** du Blueprint, puis vérifiez les journaux des deux
   services et les routes de santé ci-dessous.

Le code de l'API télécharge le snapshot demandé à partir du dépôt privé au
démarrage lorsque `HF_MODEL_REPO_ID` est renseigné et
`ENABLE_MODEL_INFERENCE=true`. Le Blueprint sélectionne `INFERENCE_BACKEND=tfidf`.
`HF_TOKEN` n'est jamais placé dans le dépôt. Le système de fichiers Render Free
étant éphémère, l'artefact sera retéléchargé après un redémarrage ou une mise en
veille.

## Vérification

- `https://<api>.onrender.com/health` doit répondre `200` si le processus API
  tourne.
- `https://<api>.onrender.com/ready` doit répondre `200` une fois le pipeline
  téléchargé et chargé ; `503` indique que l'artefact ou le secret HF manque ou
  n'est pas accessible.
- Envoyez un texte à `POST https://<api>.onrender.com/predict` pour tester
  l'inférence.
- Le frontend Streamlit doit être accessible à l'URL Render du service frontend.

Le service gratuit s'endort après 15 minutes sans trafic et son redémarrage peut
prendre environ une minute. Cette configuration reste une démonstration, et le
modèle X-FACT n'est pas validé pour le malgache ou le contexte de Madagascar.

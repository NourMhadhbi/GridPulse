# GridPulse

**Comprendre, prévoir et mieux piloter la consommation d'électricité des foyers à partir de millions de relevés de compteurs intelligents.**

---

## 1. En bref

Chaque foyer équipé d'un compteur intelligent envoie un relevé de sa consommation d'électricité toutes les 30 minutes. À l'échelle d'une ville, cela représente des centaines de millions de mesures.

GridPulse transforme cette masse de données brutes, souvent incomplètes et désordonnées, en prévisions de la consommation journalière des foyers pour le lendemain (J+1).

## 2. Le problème

Un fournisseur d'électricité fait face à plusieurs difficultés :

- **Des données volumineuses et imparfaites** : relevés manquants, doublons, valeurs incohérentes, informations dispersées dans plusieurs fichiers.
- **Des prévisions peu précises**, qui compliquent la planification de la production et l'estimation des factures.

## 3. L'objectif

Mettre en place une chaîne complète de traitement des données, de la donnée brute jusqu'à un service de prévision exploitable, afin de :

1. **Centraliser et nettoyer** les données de consommation, de météo et de calendrier, pour disposer d'une base fiable.
2. **Prévoir** la consommation des foyers pour le lendemain.
3. **Exposer les prévisions** dans une API utilisable par d'autres applications.
4. **Surveiller** la qualité des données et les performances du modèle dans le temps, puis le ré-entraîner si nécessaire.

## 4. Les données

Le projet s'appuie sur un jeu de données public réel, issu du projet _Low Carbon London_ (UK Power Networks) et disponible sur Kaggle :

**Smart Meters in London**
https://www.kaggle.com/datasets/jeanmidev/smart-meters-in-london

|                              |                                                               |
| ---------------------------- | ------------------------------------------------------------- |
| Foyers suivis                | 5 567 foyers londoniens                                       |
| Période                      | Novembre 2011 à février 2014                                  |
| Fréquence                    | Un relevé toutes les 30 minutes                               |
| Volume                       | Environ 167 millions de lignes, soit environ 10 Go            |
| Informations complémentaires | Météo, jours fériés, catégorie socio-démographique des foyers |

Les données comprennent également des foyers soumis à un tarif dynamique en 2013. Le type de tarif et le calendrier correspondant peuvent être utilisés comme variables explicatives de la prévision.

### Fichiers et colonnes principales

| Fichier                                      | Contenu                                                         | Colonnes principales                                                                          |
| -------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Relevés demi-horaires (`halfhourly_dataset`) | Une ligne par foyer et par demi-heure                           | `LCLid` (foyer), `tstp` (date et heure), `energy(kWh/hh)` (kWh sur 30 min)                    |
| Agrégats journaliers (`daily_dataset`)       | Somme, moyenne, max, min, médiane et nombre de relevés par jour | `LCLid` (foyer), jour, statistiques de consommation de la journée                             |
| Journées en colonnes (`hhblock_dataset`)     | Une journée par ligne                                           | 48 colonnes, une par demi-heure                                                               |
| Foyers (`informations_households`)           | Description de chaque foyer                                     | `LCLid`, `stdorToU` (tarif fixe ou dynamique), `Acorn` (groupe), `file` (bloc de ses relevés) |
| Groupes ACORN (`acorn_details`)              | Profil de population de chaque groupe                           | Description socio-démographique                                                               |
| Météo (horaire et journalière)               | Conditions météo                                                | `temperature`, `humidity`, `windSpeed`, `icon`, `summary`, `precipType`                       |
| Jours fériés (`uk_bank_holidays`)            | Jours fériés britanniques                                       | `date`, `type`                                                                                |

## 5. Ce que fait le projet

1. **Collecter et ranger** les données dans un lac de données et un entrepôt de données.
2. **Explorer** les données (analyse exploratoire) pour comprendre leurs forces et leurs défauts.
3. **Nettoyer et préparer** les données avec Spark : valeurs manquantes, doublons, valeurs anormales.
4. **Transformer** les données : croisements entre fichiers, calculs agrégés et création des variables utiles à l'apprentissage automatique.
5. **Simuler l'arrivée de nouvelles données chaque jour** avec Kafka et Spark Streaming, pour préparer les variables nécessaires à la prévision du lendemain.
6. **Entraîner, comparer et suivre** des modèles de prévision de consommation J+1.
7. **Servir les prévisions** par une API, **surveiller** les données et le modèle, puis le **ré-entraîner** si nécessaire.

## 6. Architecture

```mermaid
flowchart TB
    subgraph ING["Ingestion"]
        A["Dataset Kaggle<br/>versionné DVC"] --> B["Producteur<br/>rejeu en Python"]
        B --> C["Apache Kafka<br/>topics relevés"]
    end
    subgraph TRA["Traitement"]
        D["Spark batch<br/>historique"]
        E["Spark Streaming<br/>validation"]
    end
    subgraph STO["Stockage"]
        F["SeaweedFS<br/>stockage objet S3, Parquet"]
        G["PostgreSQL<br/>data warehouse"]
    end
    subgraph MLS["ML et service"]
        H["scikit-learn<br/>HistGradientBoosting"]
        I["MLflow<br/>suivi, registry"]
        J["FastAPI<br/>prédictions"]
    end
    subgraph MON["Monitoring"]
        K["Prometheus<br/>métriques API"]
        L["Grafana<br/>dashboards"]
        M["Evidently<br/>dérive données"]
    end
    subgraph TRV["Transversal : orchestration, CI/CD, tests"]
        N["Airflow<br/>orchestration"]
        O["GitHub Actions<br/>CI/CD, Docker"]
        P["Pytest<br/>+ Deepchecks"]
    end

    A --> D
    C --> E
    D --> F
    E --> G
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    M -->|"ré-entraînement"| H

    classDef data fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef ml fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef ops fill:#F1EFE8,stroke:#5F5E5A,color:#444441
    class A,B,C,D,E,F,G data
    class H,I,J,K,L,M ml
    class N,O,P ops
    style TRV fill:none,stroke:#888780,stroke-dasharray:5 5
```

Légende des couleurs : vert pour les données (ingestion, traitement, stockage), violet pour le Machine Learning et le monitoring, gris pour les outils transversaux.

Le projet suit un parcours en cinq étapes, du fichier brut jusqu'à la surveillance des prévisions, complétées par des outils qui servent à toutes les étapes.

| Étape         | Rôle                                                                     | Outils                                                             |
| ------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| Ingestion     | Récupérer le jeu de données et simuler l'arrivée de nouveaux relevés     | Dataset Kaggle versionné avec DVC, producteur Python, Apache Kafka |
| Traitement    | Nettoyer et préparer les données, en historique et en continu            | Spark batch, Spark Streaming                                       |
| Stockage      | Conserver les données brutes et les données prêtes à analyser            | SeaweedFS (stockage objet compatible S3, lac Parquet), PostgreSQL (entrepôt de données) |
| ML et service | Entraîner, suivre et publier le modèle de prévision                       | scikit-learn (HistGradientBoosting), MLflow, FastAPI                 |
| Monitoring    | Suivre l'API, afficher les indicateurs et détecter la dérive des données | Prometheus, Grafana, Evidently                                     |
| Transversal   | Orchestrer, automatiser et tester                                        | Airflow, GitHub Actions, Pytest, Deepchecks                        |

Quand Evidently détecte une dérive importante des données, un nouvel entraînement est déclenché : c'est la boucle de ré-entraînement visible sur le schéma.

### Démarrer le stockage local

Le fichier `docker-compose.yml` démarre SeaweedFS (API S3 sur le port 8333) et PostgreSQL (port hôte 5433, port conteneur 5432). Les ports sont liés à `127.0.0.1` pour limiter l'accès à la machine locale. Les données persistent dans des volumes Docker nommés.

Depuis la racine du dépôt, copie `.env.example` vers `.env`, puis remplace les deux valeurs de démonstration par des secrets locaux. Ne partage pas et ne committe pas le fichier `.env`. Ensuite, récupère les images et démarre les services :

```powershell
Copy-Item .env.example .env
# Modifie .env avec des valeurs locales non partagées.
docker compose pull
docker compose up -d
docker compose ps
docker compose exec postgres pg_isready
```

SeaweedFS est configuré pour créer les buckets `gridpulse-bronze` et `gridpulse-silver`. Les identifiants S3 locaux sont `SEAWEEDFS_ACCESS_KEY` et `SEAWEEDFS_SECRET_KEY` dans `.env`. Le déploiement `weed mini` est destiné au développement ; prévoir une configuration distribuée et des images épinglées avant toute utilisation en production.

Depuis la racine du dépôt, après avoir activé `.venv`, installe uniquement le pilote PostgreSQL requis (s'il n'est pas déjà installé), puis synchronise la couche silver :

```powershell
python -m pip install "psycopg[binary]"
python scripts\sync_storage.py
```

Le script envoie les Parquet silver finaux dans le bucket `gridpulse-silver` (en ignorant les dossiers internes commençant par `_`) et indexe leurs chemins, tailles et empreintes SHA-256 dans `artifact_catalog`. Il charge aussi les prédictions de test et la version MLflow `champion` dans `forecast_predictions`. Une nouvelle exécution ignore les fichiers identiques et met à jour les lignes de prédiction correspondantes.

Pour se connecter depuis la machine hôte, PostgreSQL est disponible sur `127.0.0.1:5433` (base `gridpulse`). Depuis un autre conteneur Compose, utiliser l'hôte `postgres` et le port `5432`.

### Servir la prévision J+1 avec MLflow centralisé

L'API et le script d'enregistrement utilisent le serveur MLflow Compose (`http://127.0.0.1:5000`). Le registre et les métadonnées MLflow sont stockés dans PostgreSQL ; le serveur MLflow transmet les artefacts du modèle vers le préfixe `mlflow-artifacts/` du bucket SeaweedFS `gridpulse-silver`. Les identifiants S3 ne sont utilisés que par le conteneur MLflow. PostgreSQL héberge les tables MLflow et les tables métier de l'API dans la même base.

Ajoute cette variable à ton `.env` local (sans remplacer les autres valeurs) :

```text
MLFLOW_TRACKING_URI=http://127.0.0.1:5000
```

Depuis la racine du dépôt, démarre d'abord PostgreSQL, SeaweedFS et MLflow :

```powershell
docker compose up -d postgres seaweedfs mlflow
docker compose ps
```

Attends que MLflow soit `healthy`. Puis, avec `.venv` activé, publie le modèle champion déjà entraîné vers le registre central. Cette commande crée une version MLflow et positionne l'alias `champion` :

```powershell
python scripts\register_forecast_champion.py
```

Enfin, démarre l'API, Prometheus et Grafana dans Compose :

```powershell
docker compose up -d --build api prometheus grafana
```

L'API résout `models:/gridpulse-forecast@champion` au démarrage via le serveur MLflow, puis charge le modèle enregistré depuis SeaweedFS. Après avoir changé l'alias dans MLflow, redémarre le conteneur API pour charger la nouvelle version. L'image Docker de l'API ne contient pas une copie figée du modèle.

Vérifie les services dans `docker compose ps`, la santé de l'API via `http://127.0.0.1:8000/health` et la documentation interactive via `http://127.0.0.1:8000/docs`. Si une ancienne API Uvicorn occupe déjà le port `8000`, arrête-la avant de démarrer le conteneur.

`GET /health` indique la version chargée ; `GET /schema` retourne les variables exigées par `POST /predict`. Le endpoint de prévision attend l'identifiant du foyer, la date prévue et les variables déjà préparées par le pipeline ML (retards de consommation, calendrier, météo et profil du foyer) ; l'API ne transforme pas encore les données brutes.

Au démarrage, l'API prépare la table `forecast_predictions` dans PostgreSQL et autorise une valeur réelle nulle pour les prévisions qui n'ont pas encore été mesurées. Chaque requête valide à `POST /predict` enregistre ou met à jour la prévision du foyer, pour la date et la version du modèle utilisées. Si PostgreSQL est indisponible, l'API signale l'échec au lieu de renvoyer une réponse de succès non persistée.

L'API expose également `/metrics` au format Prometheus avec le nombre et la durée des requêtes HTTP. Prometheus est configuré pour collecter les métriques du conteneur API à `api:8000` sur le réseau Compose. Consulte `http://127.0.0.1:9090/targets` pour vérifier que la cible `gridpulse-api` est `UP`, puis `http://127.0.0.1:9090` pour explorer les métriques HTTP et les métriques de qualité (`gridpulse_forecast_mae_kwh`, `gridpulse_forecast_rmse_kwh`, `gridpulse_forecast_wape_percent`).

Prometheus évalue aussi des règles d'alerte, visibles dans `http://127.0.0.1:9090/alerts` : `GridPulseApiDown` passe en alerte si l'API est indisponible pendant une minute ; `GridPulseHighHttp5xxRate` se déclenche si au moins cinq erreurs 5xx représentent plus de 5 % des requêtes pendant cinq minutes ; `GridPulseModelWapeHigh` se déclenche si le WAPE dépasse 20 % pendant 15 minutes avec au moins 30 prévisions évaluées. Les règles apparaissent dans Prometheus, mais aucune notification par courriel ou messagerie n'est configurée.

#### Rejouer une prévision historique sans modifier les métriques

Pour vérifier que l'API sait traiter une ligne du jeu de test, le script suivant prépare un corps de requête à partir des Parquet Silver et affiche la consommation réellement observée. Il ne fait pas lui-même l'appel `POST` :

```powershell
python scripts\build_historical_predict_payload.py
```

Le script écrit `data\historical_predict_payload.json`. Après toute modification du code de l'API, reconstruis et redémarre le conteneur :

```powershell
docker compose up -d --build api
```

Envoie ensuite le payload à l'API en désactivant sa persistance. C'est important pour ce rejeu : la date historique existe déjà dans le jeu de test et ne doit pas remplacer une ligne utilisée par les métriques :

```powershell
$body = Get-Content .\data\historical_predict_payload.json -Raw
$result = Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/predict?persist=false" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
$result
```

Compare `prediction_kwh` dans la réponse avec la consommation réelle affichée par le script. Cette vérification porte sur un seul exemple ; elle ne remplace pas une évaluation statistique. De plus, les variables météo sont celles observées à la date historique cible : ce rejeu valide l'intégration et la cohérence des variables, pas une simulation opérationnelle utilisant des prévisions météo disponibles la veille.

#### Suivi de dérive des variables d'entrée

L'API enregistre les variables envoyées au modèle pour chaque prévision persistée. Le suivi compare les distributions des 500 dernières requêtes maximum à une référence construite sur un échantillon déterministe du jeu de test historique. Il calcule le PSI par variable ; une variable est signalée à partir de `0.2`. Il faut au moins 30 prévisions récentes avant de calculer la dérive. Les appels `POST /predict?persist=false` ne sont volontairement pas enregistrés.

Après avoir reconstruit l'API avec la version qui conserve les variables, démarre-la puis crée la référence pour la version champion actuellement servie :

```powershell
docker compose up -d --build api
docker compose restart prometheus grafana
python scripts\build_drift_reference.py
```

Le script affiche la version du modèle, la taille de l'échantillon utilisé et le nombre de lignes historiques incomplètes ignorées. La référence est enregistrée dans PostgreSQL. Vérifie son état avec :

```powershell
Invoke-RestMethod http://127.0.0.1:8000/drift-metrics
```

Le statut sera `insufficient_data` jusqu'à l'enregistrement d'au moins 30 prévisions persistées avec cette version du modèle ; avant la création de la référence, il sera `baseline_missing`. Ensuite, `GET /drift-metrics` retourne le PSI et le statut de chaque variable ; `/metrics` les expose à Prometheus. L'alerte `GridPulseFeatureDriftDetected` se déclenche si au moins une variable dépasse le seuil pendant 15 minutes avec un échantillon suffisant. Les prévisions d'avant cette mise à jour ne sont pas incluses, car leurs variables d'entrée n'étaient pas conservées. Après l'enregistrement d'une nouvelle version champion, relance ce script pour créer sa référence propre.

#### Airflow : rejeu historique manuel

Le dataset disponible se termine en 2014 : il ne permet pas une prévision opérationnelle pour demain en 2026. Le DAG Airflow fourni est donc un **rejeu de démonstration déclenché manuellement**. Le payload et sa consommation réelle sont d'abord préparés sur l'hôte avec `.venv`, puis Airflow les envoie au modèle via l'API avec `persist=false` et affiche l'erreur dans les journaux. Cette séparation évite une incompatibilité de lecture Parquet entre les dépendances locales et l'image Airflow. Le DAG ne planifie pas de tâche quotidienne et ne modifie ni les métriques ni l'historique de production. Une vraie planification quotidienne attendra une source récente de consommation et de météo.

Définis un mot de passe local dans `.env` (sans le partager) :

```text
AIRFLOW_ADMIN_USERNAME=admin
AIRFLOW_ADMIN_PASSWORD=choisir-un-mot-de-passe-local
```

À la racine du dépôt, lance Airflow avec son profil Compose :

```powershell
docker compose --profile airflow up -d --build airflow-init airflow-webserver airflow-scheduler
docker compose ps
```

Avant chaque rejeu, prépare les deux fichiers sur l'hôte avec les Parquet locaux :

```powershell
python scripts\build_historical_predict_payload.py
```

Cette commande produit le payload et son fichier compagnon `.meta.json` dans `data`. Pour sélectionner une autre date historique, précise-la explicitement, par exemple :

```powershell
python scripts\build_historical_predict_payload.py --forecast-date 2014-01-15
```

La date choisie doit exister dans le jeu de test et disposer de variables historiques complètes. Tu peux aussi filtrer un foyer avec `--household-id MAC000003`. Après chaque génération, ouvre `http://127.0.0.1:8082`, connecte-toi avec les identifiants définis dans `.env`, active le DAG `gridpulse_historical_forecast_replay` s'il est en pause et déclenche-le manuellement. Consulte le journal de la tâche `replay_historical_forecast` pour la prévision et son écart avec la valeur observée. Après une modification du code Airflow, reconstruis et recrée les services avec `docker compose --profile airflow up -d --build --force-recreate airflow-init airflow-webserver airflow-scheduler`. Le suivi de dérive restera `insufficient_data` tant qu'il n'y aura pas 30 prévisions de fonctionnement persistées ; ce DAG de rejeu ne les alimente volontairement pas.

Cette configuration locale utilise une base PostgreSQL dédiée à Airflow et `SequentialExecutor`. La base de métadonnées Airflow reste séparée des tables métier/MLflow et évite les verrous SQLite entre le scheduler et le webserver. Elle sert au développement et à la démonstration, pas à un déploiement de production.

#### Traitement historique batch et simulation Kafka/Spark Streaming

Le pipeline sépare les périodes pour éviter de traiter deux fois les mêmes jours :

- **Batch Spark** : les agrégats journaliers Silver antérieurs au `2014-01-01` sont filtrés et écrits dans `data/processed/historical_batch`.
- **Streaming simulé** : une petite tranche du `2014-01-01` au `2014-02-28` est préparée sur l'hôte, publiée dans Kafka par Airflow, puis validée en continu par Spark Structured Streaming. Les événements valides sont écrits dans `data/processed/realtime_stream`; les événements rejetés sont conservés dans `data/processed/rejected_stream`.

Le jeu s'arrête en 2014 : « temps réel » désigne ici un **rejeu historique chronologique avec une pause entre les messages**, et non une source live actuelle. Les variables sont préparées sur l'hôte à partir des données historiques, puis transmises dans les événements Kafka. Spark valide et stocke les agrégats et leurs variables ; Airflow appelle ensuite l'API pour calculer les prévisions.

Lancer d'abord le batch historique :

```powershell
docker compose --profile data-pipeline run --build --rm spark-batch
```

Vérifie que l'API et le modèle champion sont démarrés, puis prépare un flux d'une semaine pour 20 foyers maximum. Le script lit les Parquet localement avec l'environnement Python du projet, calcule les variables requises par la version servie de l'API et écrit un JSONL lisible par Airflow :

```powershell
python scripts\prepare_stream_replay.py --start-date 2014-01-01 --end-date 2014-01-07 --max-households 20
```

Démarrer Kafka, créer le topic avant le démarrage du consommateur Spark, puis démarrer Airflow et Spark :

```powershell
docker compose --profile data-pipeline --profile airflow up -d --build kafka kafka-init airflow-init airflow-webserver airflow-scheduler spark-streaming
docker compose ps
```

Dans `http://127.0.0.1:8082`, active puis déclenche manuellement le DAG `gridpulse_streaming_replay`. Il publie les événements dans le topic `gridpulse.daily.readings` à raison d'environ 10 messages par seconde. Spark consomme ensuite le topic, par micro-lots de 20 messages, et ses journaux affichent le nombre de lignes valides et rejetées par micro-lot. Après la publication, la tâche Airflow `predict_stream_forecasts` attend que Spark ait écrit les événements, associe chaque agrégat accepté à ses variables préparées et appelle `/predict?persist=false` pour chaque foyer-jour. Les prévisions, valeurs réelles et erreurs sont enregistrées dans `data/processed/realtime_stream_predictions/<replay_id>.parquet`; le DAG affiche aussi MAE, RMSE et WAPE dans ses journaux. Les appels ne modifient pas les tables ni les métriques de l'API. Cette évaluation de démonstration utilise la météo observée à la date cible. Le service Spark reste en écoute après la fin du rejeu, mais n'effectue plus de calcul coûteux en l'absence de nouveaux messages.

Vérifier la sortie depuis PowerShell :

```powershell
Get-ChildItem .\data\processed\historical_batch -Recurse -Filter *.parquet
Get-ChildItem .\data\processed\realtime_stream_recovery -Recurse -Filter *.parquet
Get-ChildItem .\data\processed\rejected_stream_recovery -Recurse -Filter *.json
docker compose logs --tail 50 spark-streaming
```

Le réseau Compose `data-pipeline` est dédié à Kafka et Spark ; le scheduler Airflow est également connecté au réseau applicatif pour appeler l'API, et au réseau de données pour publier dans Kafka. Le service `kafka-init` crée le topic et attend la disponibilité effective de l'API Kafka avant que Spark ne démarre. Le contrôle de santé Kafka teste l'ouverture du port local du broker. Pour un petit rejeu local, Spark utilise un cœur, limite chaque micro-lot à 20 messages et réduit le nombre de partitions shuffle. Les écritures Parquet/JSON sont isolées par numéro de micro-lot et remplacées de façon idempotente si Spark doit reprendre un lot. Le scheduler Airflow peut écrire uniquement dans `data/processed` afin d'enregistrer le Parquet des prévisions ; les autres données sont montées en lecture seule.

En cas de récupération après une panne Kafka/Spark, ne réutilise pas les anciens checkpoints : la configuration dédiée écrit alors dans `data/processed/realtime_stream_recovery` et `data/processed/checkpoints/daily_stream_recovery`. Les anciens résultats et checkpoints restent conservés pour diagnostic. Après une modification des DAG ou scripts, reconstruis l'image Airflow avec `docker compose --profile airflow up -d --build --force-recreate airflow-init airflow-webserver airflow-scheduler`.

Si le même rejeu est publié plusieurs fois, Spark peut écrire plusieurs copies d'un même événement dans des micro-lots différents. Pour créer une sortie analytique dédupliquée sans modifier les sorties brutes de récupération, exécute :

```powershell
python scripts\compact_stream_replay.py
```

Le script conserve une ligne par `replay_id`, `household_id` et `day`, et refuse les doublons dont les valeurs sont contradictoires. La sortie est créée dans `data/processed/realtime_stream_curated.parquet`; si elle existe déjà, choisis un autre chemin avec `--output` plutôt que de l'écraser.

#### Tableau de bord Grafana

Ajoute un mot de passe local non partagé dans `.env` :

```text
GRAFANA_ADMIN_PASSWORD=choisir-un-mot-de-passe-local
```

Puis, à la racine du dépôt, démarre Grafana (l'image est téléchargée au premier lancement) :

```powershell
docker compose up -d grafana
```

Ouvre `http://127.0.0.1:3001` et connecte-toi avec l'utilisateur `admin` et le mot de passe défini dans `.env`. Le port local `3001` est redirigé vers le port `3000` de Grafana pour éviter les conflits avec un autre service. La source Prometheus et le tableau de bord **GridPulse - Monitoring** sont provisionnés automatiquement. Le tableau affiche la disponibilité de l'API, le débit de requêtes, la latence p95, les erreurs HTTP 5xx, le MAE/RMSE/WAPE, le nombre de prévisions évaluées et le PSI par variable. La cible `gridpulse-api` doit être `UP` dans Prometheus pour que les panneaux aient des données.

`GET /model-metrics` renvoie aussi le nombre de prévisions évaluées, le MAE, le RMSE et le WAPE du modèle actuellement servi. Ces indicateurs utilisent les lignes de `forecast_predictions` qui ont une consommation réelle (`actual_kwh`). Les métriques déjà disponibles mesurent le jeu de test chargé ; les prévisions en production ne seront évaluées qu'une fois leur consommation réelle renseignée.

#### Tests automatisés de l'API

Les tests utilisent `unittest` (inclus avec Python) et des doubles pour PostgreSQL ; ils ne modifient pas la base locale et ne nécessitent ni démarrage Docker ni installation supplémentaire. Depuis la racine du dépôt, avec `.venv` activé :

```powershell
python -m unittest discover -s tests -v
```

La suite vérifie la sauvegarde des prévisions, la validation des variables, l'enregistrement des consommations réelles, les métriques du modèle et la gestion d'une erreur PostgreSQL.
Le workflow GitHub Actions `.github/workflows/tests.yml` exécute automatiquement cette suite à chaque push et pull request. Le modèle et sa version MLflow sont simulés pendant les tests : le registre MLflow local et PostgreSQL ne sont pas nécessaires.

Quand la consommation d'un foyer est connue, `PUT /actuals` renseigne les prévisions correspondantes encore en attente. L'endpoint ne modifie pas les valeurs réelles déjà présentes (notamment celles du jeu de test) et renvoie `404` si aucune prévision en attente n'existe pour le foyer et la date. La consommation doit être positive ou nulle. Exemple dans PowerShell, avec l'identifiant et la date de la prévision réelle :

```powershell
$body = @{
    household_id = "IDENTIFIANT_DU_FOYER"
    forecast_date = "2026-12-06"
    actual_kwh = 12.34
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri http://127.0.0.1:8000/actuals `
    -Method Put `
    -ContentType "application/json" `
    -Body $body
```

Une fois la valeur réelle enregistrée, `GET /model-metrics` et les métriques Prometheus incluent automatiquement cette prévision dans l'évaluation du modèle champion.

## 7. Question métier

| Question                                      | Intérêt                                                                |
| --------------------------------------------- | ---------------------------------------------------------------------- |
| **Combien un foyer va-t-il consommer demain ?** | Mieux planifier la demande et estimer les consommations journalières. |

## 8. À qui s'adresse le projet

- **Les analystes de l'énergie**, pour anticiper la demande.
- **Le service client et la facturation**, pour estimer et vérifier les consommations.
- **Les équipes techniques**, pour suivre la qualité des données et les performances des prévisions.

## 9. Résultats attendus

- Des données propres, centralisées et documentées.
- Des prévisions de consommation plus fiables qu'une simple estimation de base.
- Une API pour rendre les prévisions accessibles aux applications métier.
- Un suivi de la qualité des données et des performances du modèle, avec alertes en cas de dérive.

## 10. Pourquoi ce projet est intéressant

- Il repose sur des **données réelles et volumineuses**, avec les défauts que l'on rencontre en entreprise.
- Il couvre **toute la chaîne** : de la donnée brute jusqu'au service de prévision, en passant par le nettoyage, la modélisation et la surveillance.
- Il répond à un **besoin concret** : anticiper la consommation d'électricité, un enjeu à la fois économique et environnemental.

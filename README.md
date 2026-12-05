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

#### Tableau de bord Grafana

Ajoute un mot de passe local non partagé dans `.env` :

```text
GRAFANA_ADMIN_PASSWORD=choisir-un-mot-de-passe-local
```

Puis, à la racine du dépôt, démarre Grafana (l'image est téléchargée au premier lancement) :

```powershell
docker compose up -d grafana
```

Ouvre `http://127.0.0.1:3001` et connecte-toi avec l'utilisateur `admin` et le mot de passe défini dans `.env`. Le port local `3001` est redirigé vers le port `3000` de Grafana pour éviter les conflits avec un autre service. La source Prometheus et le tableau de bord **GridPulse - Monitoring** sont provisionnés automatiquement. Le tableau affiche la disponibilité de l'API, le débit de requêtes, la latence p95, les erreurs HTTP 5xx, le MAE/RMSE/WAPE et le nombre de prévisions évaluées. La cible `gridpulse-api` doit être `UP` dans Prometheus pour que les panneaux aient des données.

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

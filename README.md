# Rétention des clients télécom

**Problématique :** quels clients risquent de résilier leur abonnement, quels sont les facteurs associés à leur départ et lesquels contacter en priorité lorsque le budget de rétention est limité ?

Ce projet consiste à analyser les données clients d'un opérateur télécom afin de mieux comprendre les comportements de résiliation (*churn*), de construire des modèles prédictifs et d'identifier les clients sur lesquels concentrer les efforts de rétention.

**Données utilisées :** Telco Customer Churn, jeu de données d'exemple publié par IBM, comprenant 7 043 clients et 21 colonnes.

## 1. Objectifs du projet

Le projet repose sur plusieurs axes complémentaires :

- **Analyse exploratoire :** comprendre les caractéristiques des clients qui résilient leur abonnement.
- **Classification :** prédire les clients susceptibles de résilier.
- **Optimisation du seuil :** adapter les décisions aux coûts métier des erreurs de prédiction.
- **Régression :** estimer les charges mensuelles des clients.
- **Détection d'anomalies :** identifier les profils atypiques et les écarts de facturation.
- **Segmentation :** regrouper les clients selon leurs caractéristiques.
- **Règles d'association :** identifier les services fréquemment souscrits ensemble et les combinaisons associées au churn.
- **Priorisation :** établir une liste de clients à contacter en fonction du gain estimé.
- **Visualisation :** présenter les résultats dans un tableau de bord interactif.

## 2. Structure du projet

```text
telco-customer-churn/
│
├── data/
│   └── Telco-Customer-Churn.csv
│
├── api/
│   ├── main.py
│   └── schemas.py
│
├── app/
│   └── dashboard.py
│
├── src/
│   ├── config.py
│   │
│   ├── data/
│   │   ├── data.py
│   │   └── cleaning.py
│   │
│   ├── analysis/
│   │   ├── eda_target.py
│   │   ├── eda_categories.py
│   │   └── eda_numeric.py
│   │
│   ├── features/
│   │   ├── features.py
│   │   ├── preprocessing.py
│   │   └── split.py
│   │
│   ├── classification/
│   │   ├── clf_compare.py
│   │   ├── clf_tune.py
│   │   ├── clf_evaluate.py
│   │   ├── clf_threshold.py
│   │   └── explain.py
│   │
│   ├── regression/
│   │   ├── reg_compare.py
│   │   └── reg_evaluate.py
│   │
│   ├── anomalies/
│   │   ├── anomaly_profiles.py
│   │   └── anomaly_billing.py
│   │
│   ├── clustering/
│   │   ├── cluster_select.py
│   │   └── cluster_profiles.py
│   │
│   ├── association/
│   │   ├── baskets.py
│   │   ├── rules_services.py
│   │   └── rules_churn.py
│   │
│   └── retention/
│       └── prioritize.py
│
├── tests/
│   ├── test_cleaning.py
│   ├── test_features.py
│   └── test_leakage.py
│
├── models/
│   ├── churn.joblib
│   └── charges.joblib
│
├── outputs/
│   └── résultats, graphiques et fichiers CSV
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── .gitignore
├── requirements.txt
├── main.py
└── README.md
```

**Organisation du code :**

- `data/` : chargement et nettoyage des données.
- `analysis/` : analyses exploratoires et visualisations.
- `features/` : création des variables, prétraitement et séparation des données.
- `classification/` : comparaison, optimisation et évaluation des modèles de classification.
- `regression/` : comparaison et évaluation des modèles de régression.
- `anomalies/` : détection des profils atypiques et des écarts de facturation.
- `clustering/` : sélection du nombre de clusters et analyse des segments.
- `association/` : préparation des paniers et extraction des règles d'association.
- `retention/` : calcul du gain estimé et priorisation des clients à contacter.
- `tests/` : vérification du nettoyage, des variables et de l'absence de fuite de données.
- `models/` : stockage des modèles entraînés.
- `outputs/` : stockage des résultats des analyses et des visualisations.

Les dossiers `models/` et `outputs/` sont générés automatiquement lors de l'exécution du projet. Les fichiers de modèles et de résultats ne sont donc pas nécessairement présents dans le dépôt Git.

## 3. Installation et exécution

### Installation des dépendances

```bash
pip install -r requirements.txt
```

### Exécution complète

Le fichier `main.py` permet de lancer automatiquement les différentes étapes du projet dans le bon ordre :

```bash
python main.py
```

### Exécution des tests

```bash
python -m pytest -q
```

### Lancement de l'application

Après avoir exécuté le pipeline, ouvrir deux terminaux :

```bash
uvicorn api.main:app          # terminal 1
streamlit run app/dashboard.py  # terminal 2
```

## 4. Exécution individuelle des analyses

Il est également possible de lancer chaque étape séparément.

**Chargement et préparation des données**

```bash
python -m src.data
python -m src.cleaning
```

**Analyse exploratoire**

```bash
python -m src.eda_target
python -m src.eda_categories
python -m src.eda_numeric
```

**Classification**

```bash
python -m src.clf_compare
python -m src.clf_tune
python -m src.clf_evaluate
python -m src.clf_threshold
python -m src.explain
```

**Régression**

```bash
python -m src.reg_compare
python -m src.reg_evaluate
```

**Détection des anomalies**

```bash
python -m src.anomaly_profiles
python -m src.anomaly_billing
```

**Clustering**

```bash
python -m src.cluster_select
python -m src.cluster_profiles
```

**Règles d'association**

```bash
python -m src.rules_services
python -m src.rules_churn
```

**Priorisation des clients**

```bash
python -m src.prioritize
```

---

## 5. Analyse exploratoire des données

### 5.1. Distribution du churn

Le jeu de données présente un déséquilibre entre les deux classes :

- Environ 73 % des clients n'ont pas résilié leur abonnement.
- Environ 27 % des clients ont résilié.

Cette répartition doit être prise en compte lors de la construction des modèles. L'accuracy seule ne suffit donc pas pour évaluer correctement leurs performances.

### 5.2. Analyse des variables catégorielles

L'analyse des taux de résiliation selon les catégories montre que le churn est davantage présent chez les clients :

- Ayant un contrat mensuel.
- Utilisant la fibre optique.
- Payant par chèque électronique (*Electronic Check*).
- Ne bénéficiant pas de support technique.

Ces caractéristiques permettent de mieux comprendre les profils associés aux résiliations.

### 5.3. Analyse des variables numériques

Les clients ayant résilié présentent généralement une ancienneté et des charges totales plus faibles. Ils sont également davantage représentés dans les tranches de facturation mensuelle élevées.

L'ancienneté apparaît comme une variable particulièrement intéressante pour comprendre le comportement des clients.

### 5.4. Matrice de corrélation

La matrice de corrélation met notamment en évidence :

- **Ancienneté (Tenure) :** corrélation négative de -0,35 avec le churn.
- **Charges mensuelles (MonthlyCharges) :** faible corrélation positive de 0,19.

L'ancienneté est donc davantage associée au comportement de résiliation que les charges mensuelles prises individuellement.

### Conclusion de l'analyse exploratoire

Le churn est principalement associé à une faible ancienneté, aux contrats mensuels et à certaines caractéristiques des services et des moyens de paiement.

Ces observations constituent une première base pour construire les modèles prédictifs.

## 6. Classification : prédiction du churn

L'objectif est de comparer plusieurs algorithmes afin de sélectionner celui qui distingue le mieux les clients susceptibles de résilier leur abonnement.

La comparaison est réalisée par validation croisée sur les données d'entraînement.

### 6.1. Comparaison des modèles

| Modèle | ROC-AUC | Average Precision |
|---|---:|---:|
| Gradient Boosting | **0.848** | **0.671** |
| Logistic Regression | 0.846 | 0.664 |
| Random Forest | 0.842 | 0.655 |
| KNN | 0.836 | 0.626 |
| Baseline | 0.500 | 0.265 |

**Interprétation :**

Le Gradient Boosting obtient les meilleures performances parmi les modèles testés, avec un ROC-AUC de 0.848 et une Average Precision de 0.671.

Tous les modèles surpassent nettement la baseline, ce qui montre leur capacité à mieux distinguer les clients susceptibles de résilier.

### 6.2. Évaluation sur les données de test

Après l'optimisation, le modèle Gradient Boosting est évalué sur un jeu de test indépendant.

Les résultats obtenus sont :

- ROC-AUC : 0.846.
- Average Precision : 0.663.

Les courbes ROC et Precision-Recall permettent de compléter cette évaluation.

**Courbe ROC :** avec une AUC de 0.85, le modèle présente une bonne capacité à distinguer les clients susceptibles de résilier des autres.

**Courbe Precision-Recall :** avec une Average Precision de 0.66, le modèle offre un compromis intéressant entre précision et rappel. Lorsque le rappel augmente, la précision diminue progressivement.

Ces deux indicateurs confirment les bonnes performances du modèle, tout en montrant l'intérêt d'adapter le seuil de classification au contexte métier.

### 6.3. Optimisation du seuil de classification

Le seuil de décision initial est fixé à 0.50. Cependant, dans un contexte de rétention, manquer un client susceptible de résilier peut coûter davantage qu'une fausse alerte.

Les hypothèses retenues sont :

- Coût d'un faux négatif : 500.
- Coût d'un faux positif : 100.

Le seuil optimal est recherché à partir de prédictions hors échantillon sur les données d'entraînement.

| Seuil | Coût estimé sur le test |
|---|---:|
| 0.50 | 102 300 |
| 0.14 | **62 900** |

**Résultat :** le passage du seuil de 0.50 à 0.14 permet de réduire le coût estimé d'environ 38,5 %.

Un seuil plus faible permet de détecter davantage de clients susceptibles de résilier, au prix d'un nombre potentiellement plus important de fausses alertes.

### Conclusion de la classification

Le Gradient Boosting est le meilleur modèle parmi ceux testés. L'ajustement du seuil à 0.14 améliore également son utilisation dans un contexte où les faux négatifs sont particulièrement coûteux.

## 7. Régression : prédiction des charges mensuelles

L'objectif de cette partie est de prédire une valeur numérique à partir des caractéristiques des clients.

La variable cible est `MonthlyCharges`. Les variables `TotalCharges` et `Churn` sont exclues des caractéristiques utilisées pour éviter les fuites de données.

### 7.1. Comparaison des modèles

| Modèle | R² | MAE |
|---|---:|---:|
| Ridge | **0.999** | **0.783** |
| Gradient Boosting | 0.999 | 0.859 |
| Random Forest | 0.998 | 1.027 |
| Baseline | -0.001 | 26.261 |

**Interprétation :**

- **Ridge :** obtient la meilleure performance, avec la MAE la plus faible.
- **Gradient Boosting :** présente des résultats très proches de Ridge.
- **Random Forest :** offre également de bons résultats, légèrement inférieurs.
- **Baseline :** présente des performances nettement plus faibles.

### 7.2. Évaluation du modèle Ridge

| Modèle | R² | MAE |
|---|---:|---:|
| Ridge | 0.999 | 0.79 |

Le modèle Ridge obtient de très bonnes performances sur les données de test :

- **R² = 0.999 :** le modèle explique environ 99,9 % de la variance de la variable cible sur les données de test.
- **MAE = 0.79 :** l'écart absolu moyen entre les valeurs prédites et réelles est d'environ 0,79 unité.

### Conclusion de la régression

Ridge est le meilleur modèle de régression parmi ceux testés. Il présente une erreur absolue moyenne nettement inférieure à celle de la baseline.

Il faut toutefois interpréter ce résultat avec prudence : les charges mensuelles dépendent directement des services souscrits, ce qui explique en partie ce R² particulièrement élevé.

## 8. Détection des anomalies

Deux analyses complémentaires sont réalisées afin de repérer des situations atypiques.

### 8.1. Profils clients atypiques

L'algorithme Isolation Forest est utilisé pour identifier les clients présentant des caractéristiques inhabituelles à partir de leur ancienneté, de leurs charges et du nombre de services souscrits.

**Résultat :** 141 profils atypiques identifiés.

Ces profils peuvent faire l'objet d'une analyse complémentaire.

### 8.2. Anomalies de facturation

Une deuxième analyse compare les charges mensuelles réelles aux charges estimées par le modèle de régression.

Les écarts importants sont identifiés à partir d'un seuil statistique correspondant à trois écarts-types.

**Résultat :** 59 écarts de facturation détectés.

Ces résultats constituent des pistes d'investigation et ne signifient pas nécessairement qu'il existe une erreur de facturation.

## 9. Segmentation des clients par clustering

L'objectif est de regrouper les clients selon leurs caractéristiques afin de faire apparaître des profils similaires.

Les algorithmes K-Means et Agglomerative Clustering sont comparés à l'aide de deux indicateurs :

- **Silhouette :** mesure la cohésion des groupes et leur séparation.
- **Davies-Bouldin :** mesure la similarité entre les clusters ; une valeur faible est préférable.

### 9.1. Sélection du nombre de clusters

| Algorithme | K | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| K-Means | 2 | **0.426** | 0.927 |
| K-Means | 4 | 0.421 | **0.781** |
| K-Means | 3 | 0.405 | 0.923 |
| Agglomerative | 2 | 0.404 | 0.975 |

**Conclusion :**

K-Means avec K = 2 maximise le score Silhouette, tandis que K = 4 minimise l'indice Davies-Bouldin.

K-Means avec deux clusters est retenu pour la suite de l'analyse.

### 9.2. Profilage des clusters

Les caractéristiques moyennes des deux segments sont présentées ci-dessous.

| Segment | Ancienneté | Facture mensuelle | Services | Churn | Clients |
|---|---:|---:|---:|---:|---:|
| 0 | 46.54 | 89.44 | 5.28 | 24 % | 3152 |
| 1 | 20.89 | 44.77 | 1.81 | 28 % | 3891 |

**Interprétation :**

- **Segment 0 :** clients plus anciens, utilisant davantage de services et ayant des factures mensuelles plus élevées.
- **Segment 1 :** clients moins anciens, utilisant moins de services et présentant des factures mensuelles plus faibles.

Le taux de churn est légèrement plus élevé dans le segment 1 (28 % contre 24 %).

### Conclusion du clustering

La segmentation permet d'identifier deux profils distincts : des clients anciens et multi-services, et des clients moins anciens et moins équipés.

Le deuxième segment présente un taux de résiliation légèrement supérieur et mérite donc une attention particulière.

## 10. Règles d'association avec Apriori

L'algorithme Apriori est utilisé pour identifier les combinaisons de caractéristiques et de services fréquemment rencontrées chez les clients.

Trois indicateurs permettent d'interpréter les règles :

- **Support :** proportion de clients concernés par la combinaison.
- **Confiance :** proportion des clients ayant les antécédents qui possèdent également le conséquent.
- **Lift :** mesure la force de l'association par rapport à une occurrence indépendante.

### 10.1. Associations entre les services

L'objectif est d'identifier les services fréquemment souscrits ensemble.

| Antécédents | Conséquent | Support | Confiance | Lift |
|---|---|---:|---:|---:|
| DeviceProtection, StreamingTV | StreamingMovies | 0.178 | 0.800 | 2.063 |
| DeviceProtection, StreamingMovies | StreamingTV | 0.178 | 0.786 | 2.046 |
| MultipleLines, StreamingMovies | StreamingTV | 0.172 | 0.760 | 1.977 |
| MultipleLines, StreamingTV | StreamingMovies | 0.172 | 0.767 | 1.976 |
| StreamingMovies, StreamingTV | DeviceProtection | 0.178 | 0.646 | 1.880 |

**Interprétation :**

- La première règle associe DeviceProtection et StreamingTV à StreamingMovies, avec une confiance de 80 %.
- Les lifts supérieurs à 1 indiquent des associations positives entre les services.
- Les services de streaming et la protection des appareils apparaissent régulièrement dans les mêmes combinaisons.

Ces associations permettent de mieux comprendre les habitudes de souscription des clients.

### 10.2. Associations liées au churn

Cette analyse cherche à identifier les combinaisons de caractéristiques les plus associées à la résiliation.

| Antécédents | Support | Confiance | Lift |
|---|---:|---:|---:|
| Contrat mensuel, Fibre optique, Paiement électronique | 0.112 | 0.604 | 2.275 |
| Contrat mensuel, Fibre optique, StreamingTV | 0.081 | 0.568 | 2.140 |
| Contrat mensuel, Fibre optique, Lignes multiples | 0.095 | 0.547 | 2.062 |
| Contrat mensuel, Fibre optique, Téléphone | 0.165 | 0.546 | 2.058 |
| Contrat mensuel, Fibre optique | 0.165 | 0.546 | 2.058 |

**Interprétation :**

La combinaison contrat mensuel, fibre optique et paiement électronique présente le lift le plus élevé (2.275).

Cela signifie que le churn est plus de deux fois plus fréquent dans cette combinaison que dans l'ensemble de la population, selon les règles extraites.

Les contrats mensuels et la fibre optique apparaissent régulièrement dans les associations identifiées.

**Conclusion :**

Les clients ayant un contrat mensuel, utilisant la fibre optique et payant par chèque électronique constituent un profil particulièrement intéressant à surveiller.

Ces associations permettent d'orienter les futures actions de rétention, sans pour autant établir de lien de causalité.

## 11. Priorisation des clients à contacter

Au-delà de la prédiction du churn, le projet cherche à identifier les clients pour lesquels une action de rétention pourrait présenter le meilleur intérêt économique.

Un gain potentiel est estimé à partir de la formule suivante :

```python
gain = probabilite_churn * taux_succes_offre * revenu_annuel - cout_offre
```

Les hypothèses retenues sont :

- Taux de succès estimé de l'offre : 30 %.
- Coût de l'offre : 50.
- Revenu annuel estimé : charges mensuelles × 12.

Les probabilités sont calculées à partir de prédictions hors échantillon afin d'éviter de noter un client avec un modèle qui l'a déjà utilisé pendant son entraînement.

Les clients encore actifs et présentant un gain estimé positif sont ensuite classés par ordre décroissant de gain.

Le résultat est enregistré dans :

```text
outputs/clients_prioritaires.csv
```

Cette liste permet de disposer d'une première base de ciblage pour les actions de rétention, avec des hypothèses économiques qui restent à ajuster selon le contexte réel de l'entreprise.

## 12. Application : API et tableau de bord

Une API FastAPI (`api/main.py`) sert le modèle. Le tableau de bord
(`app/dashboard.py`) propose cinq pages : vue d'ensemble, prédiction,
explicabilité, priorisation et évaluation.

### API

Lancement : `uvicorn api.main:app --reload`
Documentation interactive : http://127.0.0.1:8000/docs

| Route | Rôle |
|---|---|
| `GET /health` | État du service et du modèle |
| `POST /predict` | Probabilité, seuil métier, client à risque ou non |
| `POST /explain` | 8 principales contributions SHAP |
| `POST /prioritize` | Gain estimé et priorité |

Priorité : `haute` si gain ≥ 150, `moyenne` si gain > 0, sinon `faible`,
avec gain = probabilité × 0,30 × facture mensuelle × 12 − 50.

Erreurs : 422 (entrée invalide), 503 (modèle absent), 500 (erreur interne).

#### Exemple

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
 "gender":"Female","SeniorCitizen":"No","Partner":"No","Dependents":"No","tenure":2,
 "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
 "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
 "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
 "PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":75}'
```# API

Lancement : `uvicorn api.main:app --reload`
Documentation interactive : http://127.0.0.1:8000/docs

| Route | Rôle |
|---|---|
| `GET /health` | État du service et du modèle |
| `POST /predict` | Probabilité, seuil métier, client à risque ou non |
| `POST /explain` | 8 principales contributions SHAP |
| `POST /prioritize` | Gain estimé et priorité |

Priorité : `haute` si gain ≥ 150, `moyenne` si gain > 0, sinon `faible`,
avec gain = probabilité × 0,30 × facture mensuelle × 12 − 50.

Erreurs : 422 (entrée invalide), 503 (modèle absent), 500 (erreur interne).

## Exemple

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
 "gender":"Female","SeniorCitizen":"No","Partner":"No","Dependents":"No","tenure":2,
 "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
 "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
 "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month",
 "PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":75}'
```


## 13. Interprétation des résultats SHAP

L'analyse SHAP permet d'identifier les variables qui influencent le plus les prédictions du modèle et de comprendre leur impact sur le risque de désabonnement (*churn*).

### 1. Importance globale des variables

Les variables les plus influentes sont :

- **Contract (0.60)** : principale variable explicative.
- **tenure (0.48)** : l'ancienneté du client joue un rôle majeur.
- **InternetService (0.26)** : le type de connexion Internet influence les prédictions.
- **TechSupport, OnlineSecurity et MonthlyCharges** : contribuent également de manière importante.

Le modèle s'appuie donc principalement sur les caractéristiques contractuelles, l'ancienneté et les services souscrits.

### 2. Impact des variables

Le graphique SHAP Summary montre que :

- Les contrats mensuels augmentent le risque prédit, contrairement aux contrats de longue durée.
- Une faible ancienneté augmente généralement le risque de churn.
- L'absence de support technique et de sécurité en ligne contribue à augmenter ce risque.
- Des frais mensuels élevés et le paiement par chèque électronique ont également une contribution positive.

### 3. Explication individuelle

Le graphique Waterfall illustre une prédiction pour un client particulier. Les principales contributions positives sont :

- Ancienneté (`tenure = 1`) : +1.22
- Contrat mensuel : +0.58
- Frais mensuels : +0.33
- Internet par fibre optique : +0.31

Ces caractéristiques contribuent à augmenter le score prédit de churn, qui atteint 2.303.

### 4. Lire les graphiques SHAP

Les valeurs sont en log-cotes. Une valeur positive augmente le score de churn,
une valeur négative le diminue, par rapport à la valeur de base du modèle.

| Fichier (`outputs/`) | Lecture |
|---|---|
| `shap_global.png` | Poids moyen de chaque variable, sans indication de sens. |
| `shap_summary.png` | Un point par client et par colonne encodée. À droite : hausse du score. Couleur : valeur de la colonne (rouge = élevée). |
| `shap_waterfall.png` | Du score de base au score du client le plus à risque du jeu de test. |

Génération : `python -m src.explainability.shap_analysis`

### 5. Conclusion

L'analyse SHAP confirme l'importance du type de contrat et de l'ancienneté dans les prédictions du désabonnement. Elle permet également de comprendre l'influence des différentes caractéristiques à l'échelle globale et individuelle.

**Remarque :** les valeurs SHAP sont exprimées en log-cotes (*log-odds*) et décrivent les contributions des variables aux prédictions du modèle, sans établir de relation causale.
## 14. Résultats récapitulatifs

| Étape | Résultat |
|---|---|
| Classification | Gradient Boosting, AUC test : 0.846 |
| Seuil métier | 0.14 au lieu de 0.50 : coût de 102 300 à 62 900 |
| Variables clés | Ancienneté, contrat, type d'internet |
| Régression | Ridge, R² : 0.999, MAE : 0.79 |
| Anomalies | 141 profils atypiques, 59 écarts de facturation |
| Clustering | K-Means, 2 segments, silhouette : 0.426 |
| Règle de churn | Contrat mensuel + fibre + paiement électronique, confiance : 60,4 %, lift : 2.275 |

## 15. Limites du projet

Plusieurs limites doivent être prises en compte lors de l'interprétation des résultats :

- **Données d'exemple :** le jeu de données IBM ne contient pas de dates permettant une validation temporelle des prédictions.
- **Associations et causalité :** les règles d'association identifient des relations statistiques, mais ne prouvent pas qu'une caractéristique provoque la résiliation. Des tests A/B seraient nécessaires pour valider les actions commerciales.
- **Hypothèses économiques :** les coûts des erreurs, le coût des offres et leur taux de succès sont des hypothèses qui doivent être ajustées à partir de données métier réelles.
- **Régression :** le R² proche de 1 s'explique notamment par le fait que les charges mensuelles dépendent directement des services souscrits. Ce résultat ne doit donc pas être interprété comme une performance exceptionnelle généralisable.
- **Clustering :** K-Means avec quatre segments présente une silhouette proche de celle obtenue avec deux segments (0.421 contre 0.426) et un meilleur indice Davies-Bouldin (0.781 contre 0.927). Le choix de deux segments privilégie ici la simplicité d'interprétation.

## 16. Conclusion générale

Ce projet propose une approche globale de l'analyse et de la rétention des clients télécom.

La classification permet d'identifier les clients susceptibles de résilier, tandis que l'optimisation du seuil prend en compte le coût métier des erreurs de prédiction. Les analyses complémentaires apportent une meilleure compréhension des profils clients, des habitudes de souscription et des facteurs associés au churn.

La segmentation, les règles d'association et la détection d'anomalies enrichissent cette analyse. Enfin, la priorisation des clients et le tableau de bord Streamlit permettent de transformer les résultats obtenus en pistes d'actions concrètes.

L'objectif final est de dépasser la simple prédiction de résiliation pour proposer une démarche d'aide à la décision, orientée vers une utilisation plus efficace du budget de rétention.
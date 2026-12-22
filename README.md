# Rétention des clients télécom

**Problématique :** quels clients risquent de résilier, pourquoi, et qui contacter en priorité avec un budget limité ?

Données : Telco Customer Churn (jeu d'exemple publié par IBM, 7043 clients, 21 colonnes).

## Exécution
```bash
pip install -r requirements.txt
python main.py
python -m pytest
streamlit run app.py
```

## commandes :

python -m src.data.data

2. Comparaison des modèles
python -m src.classification.clf_compare

3. Optimisation des hyperparamètres
python -m src.classification.clf_tune

4. Évaluation du modèle
python -m src.classification.clf_evaluate

## Resultats des analyses 

### 1. Variables catégorielles
Le churn est plus élevé chez les clients ayant un contrat mensuel, utilisant la fibre optique, payant par chèque électronique et ne bénéficiant pas de support technique.

### 2. Distribution du Churn
Le dataset est déséquilibré : la majorité des clients n'ont pas résilié leur abonnement (environ 73 %), contre 27 % ayant résilié.

### 3. Matrice de corrélation
L'ancienneté (Tenure) présente la corrélation négative la plus importante avec le churn (-0,35). Les charges mensuelles ont une faible corrélation positive (0,19).

### 4. Variables numériques
Les clients ayant résilié présentent généralement une ancienneté et des charges totales plus faibles. Ils sont également davantage représentés dans les tranches de facturation mensuelle élevées.

### Conclusion générale
Le churn est principalement associé à une faible ancienneté, aux contrats mensuels et à certaines caractéristiques des services et paiements. Ces variables seront utiles pour construire un modèle prédictif de résiliation.


## 4. Comparaison des modèles de classification

| Modèle | ROC-AUC | Average Precision |
|---|---:|---:|
| Gradient Boosting | 0.848 | 0.671 |
| Logistic Regression | 0.846 | 0.664 |
| Random Forest | 0.842 | 0.655 |
| KNN | 0.836 | 0.626 |
| Baseline | 0.500 | 0.265 |

**Conclusion :** Le Gradient Boosting obtient les meilleures performances, avec un ROC-AUC de 0.848 et une Average Precision de 0.671.

**Comparaison avec la baseline :** Tous les modèles testés surpassent nettement la baseline (ROC-AUC de 0.500 et Average Precision de 0.265), ce qui montre leur capacité à mieux distinguer les clients susceptibles de résilier. Le Gradient Boosting obtient la meilleure amélioration.

## 5. Conclusion générale

Le Gradient Boosting est le meilleur modèle parmi ceux testés pour prédire le churn.

## 6. Courbes ROC et Precision-Recall

- **Courbe ROC (AUC = 0.85) :** Le modèle présente une bonne capacité à distinguer les clients susceptibles de résilier de ceux qui ne résilient pas.
- **Courbe Precision-Recall (AP = 0.66) :** Le modèle offre un compromis entre la précision et le rappel. Lorsque le rappel augmente, la précision diminue progressivement.

**Conclusion :** Les deux courbes confirment que le Gradient Boosting possède une bonne capacité prédictive. Cependant, il reste nécessaire d'ajuster le seuil de classification pour détecter davantage de clients à risque tout en limitant les fausses alertes.


## 8. Optimisation du seuil de classification

Le seuil de classification a été ajusté afin de réduire le coût des erreurs liées à la prédiction du churn.

- **Seuil initial (0.50) :** coût de 102 300.
- **Seuil optimisé (0.14) :** coût de 62 900.
- **Réduction du coût :** environ 38,5 %.

**Conclusion :** L'ajustement du seuil de 0.50 à 0.14 permet de réduire significativement le coût estimé, passant de 102 300 à 62 900. et donc le seuil de 0.14 permet de détecter davantage de clients susceptibles de résilier, réduisant ainsi les faux négatifs.


## 9. Comparaison des modèles de régression

L'objectif est de prédire une valeur numérique à partir des caractéristiques des clients.

| Modèle | R² | MAE |
|---|---:|---:|
| Ridge | **0.999** | **0.783** |
| Gradient Boosting | 0.999 | 0.859 |
| Random Forest | 0.998 | 1.027 |
| Baseline | -0.001 | 26.261 |

**Interprétation :**
- **Ridge :** obtient les meilleures performances, avec la MAE la plus faible.
- **Gradient Boosting :** présente des performances très proches de Ridge.
- **Random Forest :** offre également de bons résultats, légèrement inférieurs.
- **Baseline :** présente des performances nettement plus faibles que les autres modèles.

**Conclusion :** Ridge est le meilleur modèle de régression parmi ceux testés. Il présente une erreur absolue moyenne de 0.783, contre 26.261 pour la baseline.


### Évaluation du modèle de régression
|Modèle|	R²|	MAE|
|---|---:|---:|
|Ridge|	0.999	|0.79|

Interprétation :
- R² = 0.999 : le modèle explique environ 99,9 % de la variance de la variable cible sur les données de test.
- MAE = 0.79 : l'écart absolu moyen entre les valeurs prédites et réelles est de 0,79 unité.
Conclusion : le modèle Ridge obtient de très bonnes performances.


## 10. Sélection du nombre optimal de clusters

L'objectif est de comparer K-Means et Agglomerative Clustering afin de déterminer le meilleur nombre de clusters.

| Algorithme | K | Silhouette | Davies-Bouldin |
|---|---:|---:|---:|
| K-Means | 2 | **0.426** | 0.927 |
| K-Means | 4 | 0.421 | **0.781** |
| K-Means | 3 | 0.405 | 0.923 |
| Agglomerative | 2 | 0.404 | 0.975 |

**Conclusion :** K-Means donne les meilleurs résultats. K = 2 maximise le score Silhouette, tandis que K = 4 minimise l'indice Davies-Bouldin.
K-Means avec K = 2 est retenu.

## 11. Profilage des clusters

L'objectif est d'analyser les caractéristiques moyennes des clients de chaque segment afin d'identifier leurs comportements.

| Segment | Ancienneté | Facture mensuelle | Services | Churn | Clients |
|---|---:|---:|---:|---:|---:|
| 0 | 46.54 | 89.44 | 5.28 | 24 % | 3152 |
| 1 | 20.89 | 44.77 | 1.81 | 28 % | 3891 |

**Interprétation :**
- **Segment 0 :** clients anciens, utilisant davantage de services et ayant des factures élevées.
- **Segment 1 :** clients moins anciens, utilisant moins de services et ayant des factures plus faibles.

**Conclusion :** le clustering identifie deux profils distincts : les clients fidèles et multi-services (segment 0) et les clients moins anciens et moins équipés (segment 1), dont le taux de churn est légèrement plus élevé (28 %).



## 12. Règles d'association

L'objectif est d'identifier les services fréquemment souscrits ensemble grâce à l'algorithme Apriori.

| Antécédents | Conséquent | Support | Confiance | Lift |
|---|---|---:|---:|---:|
| DeviceProtection, StreamingTV | StreamingMovies | 0.178 | 0.800 | 2.063 |
| DeviceProtection, StreamingMovies | StreamingTV | 0.178 | 0.786 | 2.046 |
| MultipleLines, StreamingMovies | StreamingTV | 0.172 | 0.760 | 1.977 |
| MultipleLines, StreamingTV | StreamingMovies | 0.172 | 0.767 | 1.976 |
| StreamingMovies, StreamingTV | DeviceProtection | 0.178 | 0.646 | 1.880 |

**Interprétation :**
- La règle la plus forte associe DeviceProtection et StreamingTV à StreamingMovies (confiance de 80 %).
- Un lift supérieur à 1 indique une association positive entre les services.
- Les clients souscrivent fréquemment aux services de streaming et à la protection des appareils ensemble.

## 13. Analyse des facteurs associés au churn

L'objectif est d'identifier les combinaisons de caractéristiques les plus associées au départ des clients à l'aide des règles d'association Apriori.

| Antécédents | Support | Confiance | Lift |
|---|---:|---:|---:|
| Contrat mensuel, Fibre optique, Paiement électronique | 0.112 | 0.604 | 2.275 |
| Contrat mensuel, Fibre optique, StreamingTV | 0.081 | 0.568 | 2.140 |
| Contrat mensuel, Fibre optique, Lignes multiples | 0.095 | 0.547 | 2.062 |
| Contrat mensuel, Fibre optique, Téléphone | 0.165 | 0.546 | 2.058 |
| Contrat mensuel, Fibre optique | 0.165 | 0.546 | 2.058 |

**Interprétation :**
- La combinaison contrat mensuel, fibre optique et paiement électronique présente le lift le plus élevé (2.275).
- Un lift supérieur à 2 indique une association positive importante avec le churn.
- Les contrats mensuels et le paiement électronique apparaissent régulièrement dans les règles.

**Conclusion :** les contrats mensuels, la fibre optique et le paiement par chèque électronique sont fortement associés au churn. Ces combinaisons permettent d'identifier des profils de clients à surveiller en priorité.


# Résultats

| Étape | Résultat |
|---|---|
| Classification | Gradient Boosting, AUC test 0,846 |
| Seuil métier | 0,14 au lieu de 0,50 : coût test de 102 300 à 62 900 |
| Variables clés | ancienneté, type de contrat, type d'internet |
| Régression | Ridge, R² 0,999, MAE 0,79 |
| Anomalies | 141 profils atypiques, 59 écarts de facturation |
| Clustering | KMeans, 2 segments (silhouette 0,426) |
| Règle de churn | mensuel + fibre + chèque électronique : 60 % de départs (lift 2,28) |

## Limites
- Données d'exemple IBM, sans dates : pas de validation dans le temps.
- Associations, pas de causalité : valider les offres par un test A/B.
- Les coûts et le taux de succès de l'offre sont des hypothèses.
- R² proche de 1 : le prix découle des services, ce n'est pas un exploit prédictif.
- KMeans avec 4 segments obtient une silhouette proche (0,421) et un meilleur Davies-Bouldin.
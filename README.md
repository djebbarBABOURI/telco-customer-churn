# Rétention des clients télécom

**Problématique :** quels clients risquent de résilier, pourquoi, et qui contacter en priorité avec un budget limité ?

Données : Telco Customer Churn (jeu d'exemple publié par IBM, 7043 clients, 21 colonnes).

## commandes :

python -m src.data

Comparaison des modèles de classification

python -m src.clf_compare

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
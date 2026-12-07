# Rétention des clients télécom

**Problématique :** quels clients risquent de résilier, pourquoi, et qui contacter en priorité avec un budget limité ?

Données : Telco Customer Churn (jeu d'exemple publié par IBM, 7043 clients, 21 colonnes).

## commandes :

python -m src.data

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
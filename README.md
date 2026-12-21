# Century 21 — Analyse et prédiction des prix immobiliers

## Projet Data Science — DVF 2022-2025

**Auteurs : Alexandre Dufour et Rachid Tares**

Projet réalisé dans le cadre de la formation DataScientest.

## 1. Contexte métier

Le marché immobilier français présente une forte hétérogénéité
géographique et économique.

Ce projet exploite les données publiques DVF
(Demandes de Valeurs Foncières) afin de mieux comprendre
les déterminants des prix immobiliers et de développer
des modèles d'aide à l'estimation des biens résidentiels.

## 2. Objectifs

- Explorer le marché immobilier français.
- Identifier les principaux déterminants des prix.
- Nettoyer et structurer les transactions immobilières.
- Construire une référence métier fondée sur les prix locaux.
- Comparer plusieurs modèles de Machine Learning.
- Evaluer une approche Deep Learning.
- Mesurer la capacité de généralisation temporelle.
- Interpréter les prédictions et analyser les erreurs.
- Préparer une application interactive avec Streamlit.

## 3. Sources des données

Les données proviennent de la base publique DVF.

Source officielle :
https://www.data.gouv.fr/fr/datasets/demandes-de-valeurs-foncieres/

Les fichiers sources volumineux ne sont pas inclus
dans le dépôt GitHub.

Les études portent sur les maisons et les appartements.

## 4. Méthodologie

Deux études complémentaires ont été réalisées.

### Etude pluriannuelle 2022-2025 — Rachid Tares

- Exploration des données immobilières.
- Nettoyage et construction des variables explicatives.
- Entraînement sur les années 2022 et 2023.
- Validation sur l'année 2024.
- Evaluation finale sur l'année 2025.
- Comparaison des modèles statistiques et neuronaux.
- Analyse des erreurs et importance des variables.

### Etude complémentaire 2025 — Alexandre Dufour

- Analyse exploratoire des transactions.
- Construction d'un périmètre de modélisation résidentiel.
- Découpage chronologique des données.
- Construction d'une référence métier communale.
- Optimisation du modèle CatBoost.
- Comparaison avec un réseau neuronal PyTorch.
- Interprétabilité avec SHAP.
- Analyse des erreurs par segment immobilier.
- Vérification de la reproductibilité des résultats.

## 5. Principaux résultats

### Etude pluriannuelle 2022-2025

| Indicateur sur le test 2025 | Référence métier | Réseau neuronal |
|---|---:|---:|
| MAE | 62 712 EUR | 60 536 EUR |
| Erreur absolue médiane | 37 000 EUR | 35 134 EUR |
| RMSE | 465 600 EUR | 469 845 EUR |
| R2 | 0,108 | 0,092 |

Le réseau neuronal améliore la MAE de 3,5 % par rapport
à la référence métier.

### Etude complémentaire 2025

| Indicateur sur le test | Référence métier | CatBoost |
|---|---:|---:|
| MAE | 70 094,61 EUR | 66 417,57 EUR |
| Erreur absolue médiane | 38 000 EUR | 35 289,47 EUR |
| RMSE | 649 162,81 EUR | 648 780,65 EUR |
| R2 | 0,097 | 0,098 |

CatBoost améliore la MAE de 5,25 % par rapport
à sa référence métier.

Les deux études reposent sur des populations, des périodes
et des références métier différentes. Leurs performances
ne doivent donc pas être comparées directement.

## 6. Enseignements métier

La localisation géographique constitue un déterminant
majeur des prix immobiliers.

La surface, le type de bien et les caractéristiques
du terrain contribuent également à l'estimation.

Les transactions atypiques et les biens de grande valeur
restent particulièrement difficiles à modéliser.

Les modèles constituent des outils d'aide à la décision
et ne remplacent pas l'expertise d'un professionnel
de l'immobilier.

## 7. Organisation du dépôt

    Century21-DVF-DataScience/
    |
    |-- notebooks/
    |   |-- 2022-2025/
    |   |   |-- DVF_2022_2025_Etape_1_complet_V1.ipynb
    |   |   |-- DVF_2022_2025_Etape_2_complet_V1.ipynb
    |   |   |-- DVF_2022_2025_Etape_3.ipynb
    |   |
    |   |-- 2025/
    |       |-- Century21_Reproductibilite_2025.ipynb
    |
    |-- models/
    |-- references/
    |-- reports/
    |-- src/
    |-- requirements.txt
    |-- README.md
    |-- LICENSE
    |-- .gitignore

Les répertoires models, reports et src sont destinés
aux modèles entraînés, au rapport et à l'application.

## 8. Installation

Cloner le dépôt :

    git clone https://github.com/kd5t9jm9z4-eng/Century21-DVF-DataScience.git

    cd Century21-DVF-DataScience

Créer un environnement Python :

    python3 -m venv .venv

Sous macOS ou Linux :

    source .venv/bin/activate

Installer les dépendances :

    python -m pip install -r requirements.txt

Lancer Jupyter :

    jupyter notebook

## 9. Reproductibilité

Pour l'étude pluriannuelle, exécuter les trois notebooks
dans l'ordre des étapes 1, 2 et 3.

Les données DVF doivent être téléchargées et préparées
selon les noms et chemins attendus par les notebooks.

Le module model_utils.py est nécessaire à l'étape 3.

Le notebook complémentaire 2025 utilise des chemins
locaux dans le répertoire Downloads.

Ces chemins doivent être adaptés à l'environnement
de l'utilisateur. La comparaison finale avec les résultats
historiques nécessite également les artefacts originaux.

Les versions exactes des dépendances restent à documenter.

## 10. Application Streamlit

Une application interactive est prévue pour présenter :

- Les caractéristiques du bien immobilier.
- Une estimation du prix de vente.
- La référence métier locale.
- Une comparaison des deux estimations.
- Les limites et précautions d'interprétation.

Le déploiement nécessite les modèles entraînés,
leurs composants de prétraitement et le code applicatif.

## 11. Limites et perspectives

- Hétérogénéité des marchés immobiliers locaux.
- Difficulté d'identification des transactions complexes.
- Sensibilité aux valeurs immobilières extrêmes.
- Absence de certaines caractéristiques qualitatives.
- Evolution temporelle du marché immobilier.
- Enrichissement futur par des données externes.
- Surveillance de la performance des modèles.

## 12. Technologies

Python, Pandas, NumPy, SciPy, Scikit-learn,
CatBoost, PyTorch, SHAP, Matplotlib, Seaborn,
Jupyter, Streamlit et GitHub.

## 13. Auteurs

- Alexandre Dufour
- Rachid Tares

Projet Data Science — Décembre 2026.

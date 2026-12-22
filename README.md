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
- Développer une application interactive avec Streamlit.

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

```text
Century21-DVF-DataScience/
|
|-- notebooks/
|   |-- 2022-2025/
|   |   |-- DVF_2022_2025_Etape_1_complet_V1.ipynb
|   |   |-- DVF_2022_2025_Etape_2_complet_V1.ipynb
|   |   |-- DVF_2022_2025_Etape_3.ipynb
|   |-- 2025/
|       |-- Century21_Reproductibilite_2025.ipynb
|
|-- models/
|   |-- modele_final.joblib
|   |-- reference_metier.joblib
|
|-- src/
|   |-- app.py
|   |-- model_utils.py
|   |-- prediction.py
|
|-- tests/
|   |-- test_prediction.py
|
|-- .streamlit/
|   |-- config.toml
|
|-- references/
|-- reports/
|-- requirements.txt
|-- requirements-demo.txt
|-- requirements-demo-lock.txt
|-- README.md
|-- LICENSE
|-- .gitignore
```

## 8. Installation

### Cloner le dépôt

```bash
git clone https://github.com/kd5t9jm9z4-eng/Century21-DVF-DataScience.git
cd Century21-DVF-DataScience
```

### Environnement dédié à la démonstration

L'application a été validée sous macOS avec Python 3.13.18.

```bash
conda create -n century21 python=3.13 -y
conda activate century21
python -m pip install -r requirements-demo.txt
python -m pip check
```

Versions principales validées :

| Bibliothèque | Version |
|---|---|
| NumPy | 2.3.5 |
| Pandas | 3.1.2 |
| SciPy | 1.16.3 |
| Scikit-learn | 1.9.1 |
| Joblib | 1.5.2 |
| Streamlit | 1.69.0 |
| Altair | 5.5.0 |

Le fichier requirements-demo-lock.txt contient les versions
installées dans l'environnement de démonstration testé.

Ces versions correspondent à l'environnement de démonstration
validé, et non nécessairement à l'ensemble des environnements
historiques d'entraînement.

### Environnement scientifique

Pour les notebooks, utiliser un environnement distinct
et installer les bibliothèques de requirements.txt.

```bash
python -m pip install -r requirements.txt
PYTHONPATH="$PWD/src" jupyter notebook
```

## 9. Reproductibilité

Pour l'étude pluriannuelle, exécuter les trois notebooks
dans l'ordre des étapes 1, 2 et 3.

Les données DVF doivent être téléchargées et préparées
selon les noms et chemins attendus par les notebooks.

Le module src/model_utils.py contient les transformations
et la référence métier nécessaires à la modélisation.

Le notebook complémentaire 2025 utilise des chemins
locaux dans le répertoire Downloads.

Ces chemins doivent être adaptés à l'environnement
de l'utilisateur. La comparaison finale avec les résultats
historiques nécessite également les artefacts originaux.

Les fichiers DVF bruts ne sont pas inclus dans le dépôt.

### Validation technique automatisée

Depuis la racine du dépôt :

```bash
python -m unittest discover -s tests -v
```

Le 22 décembre 2026, les 12 tests automatisés ont réussi
dans l'environnement de démonstration sous macOS.

Les contrôles portent sur :

- La reproductibilité de trois estimations immobilières.
- La validation des surfaces et des dates.
- La gestion des valeurs manquantes ou invalides.
- La cohérence des codes géographiques.
- Les mécanismes de référence locale et de repli.

Ces tests valident le fonctionnement technique du moteur
et ne constituent pas une nouvelle évaluation statistique.

## 10. Application Streamlit

L'application interactive exploite le réseau neuronal
préentraîné de l'étude pluriannuelle 2022-2025.

Les fichiers modele_final.joblib et reference_metier.joblib
permettent de réaliser des estimations sans réentraînement.
Le prétraitement du réseau neuronal est intégré au pipeline
sérialisé.

### Lancement

Depuis la racine du dépôt :

```bash
python -m streamlit run src/app.py --server.address 127.0.0.1 --server.port 8501
```

Ouvrir ensuite http://localhost:8501 dans un navigateur.

### Fonctionnalités

- Sélection du type de bien et de sa localisation.
- Saisie de la surface, du nombre de pièces et du terrain.
- Sélection d'une date de simulation entre 2022 et 2025.
- Estimation du prix de vente par le réseau neuronal.
- Estimation issue de la référence métier locale.
- Comparaison graphique des deux estimations.
- Affichage des prix au mètre carré et des écarts.
- Présentation des performances scientifiques et des limites.

### Exemples de démonstration

Simulations fictives au 15 juin 2025 :

| Bien | Deep Learning | Référence métier |
|---|---:|---:|
| Appartement, Puteaux, 75 m², 3 pièces | 446 157 EUR | 525 000 EUR |
| Appartement, Neuilly-sur-Seine, 100 m², 4 pièces | 777 661 EUR | 1 133 848 EUR |
| Maison, Versailles, 120 m², 5 pièces, terrain 400 m² | 908 371 EUR | 1 154 400 EUR |

Ces résultats ont été vérifiés par les tests automatisés.
Les écarts entre estimations ne sont pas des erreurs
mesurées par rapport à des prix de vente réels.

L'application constitue un prototype pédagogique
d'aide à la décision, et non une expertise immobilière
ou un service officiel Century 21.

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

"""Moteur de prediction immobiliere - Century 21."""

from pathlib import Path
import math

import joblib
import numpy as np
import pandas as pd

from model_utils import VARIABLES, CAT


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"


def charger_modeles():
    """Charge les modeles entraines sans reentrainement."""
    modele = joblib.load(MODELS_DIR / "modele_final.joblib")
    reference = joblib.load(MODELS_DIR / "reference_metier.joblib")
    return modele, reference


def categories_disponibles(modele):
    """Recupere les categories apprises par le modele."""
    encodeur = (
        modele.named_steps["preparation"]
        .named_transformers_["cat"]
    )

    return {
        colonne: sorted(str(v) for v in valeurs)
        for colonne, valeurs in zip(CAT, encodeur.categories_)
    }


def preparer_bien(
    type_bien,
    departement,
    commune,
    surface_m2,
    pieces,
    terrain_m2,
    date_vente
):
    """Reproduit le feature engineering du notebook."""

    surface = float(surface_m2)

    if not math.isfinite(surface) or surface <= 0:
        raise ValueError("La surface doit etre strictement positive.")

    pieces = float(pieces) if pieces is not None else np.nan

    if not np.isfinite(pieces) or pieces <= 0 or pieces % 1 != 0:
        pieces = np.nan

    terrain = float(terrain_m2) if terrain_m2 is not None else np.nan

    if not np.isfinite(terrain) or terrain <= 0:
        terrain = np.nan

    date = pd.Timestamp(date_vente)

    if pd.isna(date):
        raise ValueError("Date invalide.")

    if not 2022 <= date.year <= 2025:
        raise ValueError("La date doit appartenir a la periode 2022-2025.")

    angle = 2 * np.pi * (date.month - 1) / 12

    return pd.DataFrame([{
        "type_bien": str(type_bien),
        "departement": str(departement),
        "commune": str(commune),
        "surface_m2": surface,
        "pieces": pieces,
        "terrain_m2": terrain,
        "date_vente": date,
        "log_surface": np.log1p(surface),
        "log_terrain": np.log1p(terrain),
        "surface_par_piece": surface / pieces,
        "jours_depuis_2022": (
            date - pd.Timestamp("2022-01-01")
        ).days,
        "mois_sin": np.sin(angle),
        "mois_cos": np.cos(angle)
    }])


def estimer_bien(modele, reference, bien):
    """Calcule les deux estimations en euros."""

    if len(bien) != 1:
        raise ValueError("Un seul bien est attendu.")

    categories = categories_disponibles(modele)

    for colonne, valeurs in categories.items():
        if bien[colonne].iloc[0] not in valeurs:
            raise ValueError(f"Categorie inconnue : {colonne}")

    departement = bien["departement"].iloc[0]
    commune = bien["commune"].iloc[0]

    if not commune.startswith(departement + "-"):
        raise ValueError("Commune et departement incoherents.")

    prediction = float(
        modele.predict(bien[VARIABLES])[0]
    )

    valeurs, niveaux = reference.predict_details(bien)

    prix_reference = float(valeurs[0])
    surface = float(bien["surface_m2"].iloc[0])

    if not all(
        np.isfinite(v) and v > 0
        for v in (prediction, prix_reference)
    ):
        raise ValueError("Estimation non valide.")

    return {
        "prix_dl": prediction,
        "prix_reference": prix_reference,
        "prix_m2_dl": prediction / surface,
        "prix_m2_reference": prix_reference / surface,
        "ecart_euros": prediction - prix_reference,
        "ecart_pct": 100 * (prediction - prix_reference) / prix_reference,
        "niveau_reference": str(niveaux[0])
    }

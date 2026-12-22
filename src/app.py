"""Application de demonstration immobiliere Century 21."""

from datetime import date

import altair as alt
import pandas as pd
import streamlit as st

from prediction import (
    charger_modeles,
    categories_disponibles,
    preparer_bien,
    estimer_bien
)

st.set_page_config(
    page_title="Century 21 - Estimation immobiliere",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background-color: #151515;
    }
    h1, h2, h3 {
        color: #C6AD70 !important;
    }
    [data-testid="stMetricValue"] {
        color: #C6AD70;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialiser():
    modele, reference = charger_modeles()
    categories = categories_disponibles(modele)
    return modele, reference, categories


def euros(valeur):
    return f"{valeur:,.0f}".replace(",", " ") + " €"


def nombre(valeur):
    return f"{valeur:,.2f}".replace(",", " ").replace(".", ",")


try:
    modele, reference, categories = initialiser()
except Exception as erreur:
    st.error(f"Erreur de chargement des modèles : {erreur}")
    st.stop()


noms_communes = {
    "92-062": "Puteaux",
    "92-051": "Neuilly-sur-Seine",
    "78-646": "Versailles"
}

niveaux_reference = {
    "commune+type_bien+tranche_surface":
        "Commune, type de bien et tranche de surface",
    "commune+type_bien":
        "Commune et type de bien",
    "departement+type_bien":
        "Département et type de bien",
    "type_bien":
        "Type de bien",
    "global":
        "Médiane nationale"
}

st.title("CENTURY 21")
st.subheader("Estimation immobilière intelligente")
st.caption("Projet Data Science | DVF 2022–2025")

st.divider()

with st.sidebar:
    st.header("Caractéristiques du bien")

    type_bien = st.selectbox(
        "Type de bien",
        categories["type_bien"]
    )

    departements = categories["departement"]

    departement = st.selectbox(
        "Département",
        departements,
        index=departements.index("92")
    )

    communes = [
        c for c in categories["commune"]
        if c.startswith(departement + "-")
    ]

    if not communes:
        st.warning("Aucune commune disponible.")
        st.stop()

    commune = st.selectbox(
        "Commune (code INSEE)",
        communes,
        index=communes.index("92-062")
        if "92-062" in communes else 0,
        format_func=lambda c: (
            f"{noms_communes[c]} ({c})"
            if c in noms_communes else c
        )
    )

    surface = st.number_input(
        "Surface habitable (m²)",
        min_value=1.0,
        max_value=10000.0,
        value=75.0,
        step=5.0
    )

    pieces = st.number_input(
        "Nombre de pièces principales",
        min_value=1,
        max_value=100,
        value=3
    )

    terrain = None

    if type_bien == "Maison":
        terrain = st.number_input(
            "Surface du terrain (m²)",
            min_value=0.0,
            value=400.0,
            step=50.0
        )

    date_vente = st.date_input(
        "Date de simulation",
        value=date(2025, 6, 15),
        min_value=date(2022, 1, 1),
        max_value=date(2025, 12, 31)
    )

    calculer = st.button(
        "Calculer l'estimation",
        type="primary",
        use_container_width=True
    )

    st.divider()
    st.caption("Modèles préentraînés — aucun réentraînement.")


st.header("Estimation du prix de vente")

if calculer:
    try:
        bien = preparer_bien(
            type_bien,
            departement,
            commune,
            surface,
            pieces,
            terrain,
            date_vente
        )

        r = estimer_bien(modele, reference, bien)

        st.success("Estimations calculées avec succès.")

        ville = noms_communes.get(commune, commune)

        st.write(
            f"**{type_bien} — {ville} — "
            f"{surface:g} m² — {pieces} pièces**"
        )

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Estimation Deep Learning",
                euros(r["prix_dl"])
            )
            st.write(
                f"**{nombre(r['prix_m2_dl'])} €/m²**"
            )

        with c2:
            st.metric(
                "Référence métier",
                euros(r["prix_reference"])
            )
            st.write(
                f"**{nombre(r['prix_m2_reference'])} €/m²**"
            )

        c3, c4 = st.columns(2)

        c3.metric(
            "Écart en euros",
            euros(r["ecart_euros"])
        )

        c4.metric(
            "Écart relatif",
            f"{r['ecart_pct']:+.2f}".replace(".", ",") + " %"
        )

        st.subheader("Comparaison des estimations")

        graphique = pd.DataFrame({
            "Méthode": [
                "Deep Learning",
                "Référence métier"
            ],
            "Prix estimé (€)": [
                r["prix_dl"],
                r["prix_reference"]
            ]
        })

        chart = alt.Chart(graphique).mark_bar(
            cornerRadiusTopLeft=5,
            cornerRadiusTopRight=5,
            size=100
        ).encode(
            x=alt.X(
                "Méthode:N",
                sort=["Deep Learning", "Référence métier"],
                axis=alt.Axis(labelAngle=0, title=None)
            ),
            y=alt.Y(
                "Prix estimé (€):Q",
                axis=alt.Axis(format=",.0f")
            ),
            color=alt.Color(
                "Méthode:N",
                scale=alt.Scale(
                    domain=["Deep Learning", "Référence métier"],
                    range=["#C6AD70", "#A7ADB5"]
                ),
                legend=None
            ),
            tooltip=[
                "Méthode:N",
                alt.Tooltip("Prix estimé (€):Q", format=",.2f")
            ]
        ).properties(height=280)

        st.altair_chart(chart, use_container_width=True)

        st.subheader("Explication métier")

        niveau = niveaux_reference.get(
            r["niveau_reference"],
            r["niveau_reference"]
        )

        st.write(f"**Niveau de référence :** {niveau}")

        st.write(
            "La référence métier repose sur les médianes "
            "historiques de prix au m², avec des niveaux "
            "de repli selon les effectifs disponibles."
        )

        if abs(r["ecart_pct"]) >= 20:
            st.warning(
                "Écart important entre les deux estimations. "
                "Une analyse complémentaire du bien est recommandée."
            )

    except Exception as erreur:
        st.error(f"Erreur de prédiction : {erreur}")

else:
    st.info(
        "Renseignez les caractéristiques du bien dans "
        "le menu de gauche, puis lancez l'estimation."
    )

st.divider()

st.header("Performances scientifiques")

st.caption(
    "Protocole multiannuel — test indépendant sur 2025 "
    "— 245 186 observations."
)

p1, p2, p3 = st.columns(3)

p1.metric("MAE Deep Learning", "60 536 €")
p2.metric("MAE référence métier", "62 712 €")
p3.metric("Réduction de la MAE", "3,5 %")

st.write(
    "Le réseau de neurones améliore l'erreur absolue "
    "moyenne globale, mais reste perfectible, notamment "
    "sur les biens de forte valeur."
)

with st.expander("Méthodologie et limites"):
    st.markdown("""
- Données DVF de 2022 à 2025.
- Développement du modèle sur 2022–2024.
- Évaluation indépendante sur 2025.
- Réseau de neurones MLP préentraîné.
- Prétraitement intégré au pipeline sauvegardé.
- Référence métier hiérarchique.
- Absence de garantie individuelle sur le prix estimé.
- Pas d'extrapolation au-delà de 2025.
""")

st.warning(
    "Prototype pédagogique d'aide à la décision. "
    "Les estimations ne constituent pas une expertise "
    "immobilière ni une estimation officielle Century 21."
)

st.divider()
st.caption(
    "Alexandre Dufour & Rachid Tares | "
    "Projet Data Science — 2026"
)

st.markdown(
    "[Consulter le projet GitHub]"
    "(https://github.com/kd5t9jm9z4-eng/"
    "Century21-DVF-DataScience)"
)

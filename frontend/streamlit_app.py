
"""Point d'entrée principal de l'application TENA AI."""

from pathlib import Path

import streamlit as st


# Configuration générale
st.set_page_config(
    page_title="TENA AI | Analyse de fiabilité",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Chargement de la feuille de style
def charger_css():
    """Charge les styles CSS de l'application."""

    chemin_css = Path(__file__).parent / "styles" / "style.css"

    with open(chemin_css, encoding="utf-8") as fichier:
        st.markdown(
            f"<style>{fichier.read()}</style>",
            unsafe_allow_html=True,
        )


charger_css()


# Définition des pages
accueil = st.Page(
    "pages/accueil.py",
    title="Accueil",
    icon="🏠",
    default=True,
)

analyse = st.Page(
    "pages/analyse.py",
    title="Nouvelle analyse",
    icon="🔎",
)

historique = st.Page(
    "pages/historique.py",
    title="Historique",
    icon="📋",
)

a_propos = st.Page(
    "pages/a_propos.py",
    title="À propos",
    icon="ℹ️",
)


# Organisation de la navigation
navigation = st.navigation(
    {
        "MENU PRINCIPAL": [
            accueil,
            analyse,
            historique,
        ],
        "INFORMATIONS": [
            a_propos,
        ],
    },
    position="sidebar",
)


# Identité du projet dans la barre latérale
with st.sidebar:
    st.markdown("---")
    st.caption("TENA AI — Projet académique")
    st.caption("Contexte : Madagascar")


# Lancement de la page sélectionnée
navigation.run()

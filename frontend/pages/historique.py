
"""Page de consultation de l'historique des analyses."""

import streamlit as st


def afficher_page():
    """Affiche l'historique des analyses."""

    st.title("Historique des analyses")

    st.write(
        """
        Retrouvez ici les informations précédemment soumises
        et les résultats de leurs analyses.
        """
    )

    st.info(
        "L'historique sera disponible lorsque le mécanisme "
        "d'enregistrement et de consultation des analyses "
        "sera intégré."
    )


afficher_page()

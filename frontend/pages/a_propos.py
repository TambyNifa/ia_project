
"""Page de présentation du projet TENA AI."""

import streamlit as st


def afficher_page():
    """Affiche les informations relatives au projet."""

    st.title("À propos de TENA AI")

    st.subheader("Présentation du projet")

    st.write(
        """
        TENA AI est un projet académique qui vise à développer
        un système d'aide à l'analyse de la fiabilité d'informations
        potentiellement trompeuses dans le contexte de Madagascar.
        """
    )

    st.subheader("Objectif")

    st.write(
        """
        Le système a pour objectif d'exploiter des techniques
        d'intelligence artificielle et d'apprentissage automatique
        afin de produire des estimations sur la fiabilité
        des informations soumises par les utilisateurs.
        """
    )

    st.subheader("Limites du système")

    st.warning(
        """
        Les résultats fournis par TENA AI sont des estimations
        algorithmiques. Ils ne constituent pas une vérification
        factuelle et ne déterminent pas définitivement la vérité
        ou la fausseté d'une information.
        """
    )

    st.caption("Projet académique — Madagascar")


afficher_page()

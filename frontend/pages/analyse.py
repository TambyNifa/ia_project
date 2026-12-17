
"""Page d'analyse d'une information dans TENA AI."""

import streamlit as st


def afficher_page():
    """Affiche le formulaire d'analyse."""

    st.title("Nouvelle analyse")

    st.write(
        """
        Soumettez une information pour préparer son analyse
        de fiabilité dans le contexte de Madagascar.
        """
    )

    with st.form("formulaire_analyse"):
        texte_information = st.text_area(
            "Information à analyser",
            placeholder="Saisissez ou collez ici l'information...",
            height=200,
        )

        langue = st.selectbox(
            "Langue de l'information",
            ["Français", "Malagasy", "Mélange français / malagasy", "Inconnue"],
        )

        soumettre = st.form_submit_button(
            "Soumettre l'information",
            use_container_width=True,
        )

    if soumettre:
        if not texte_information.strip():
            st.warning("Veuillez saisir une information avant de continuer.")
        else:
            st.info(
                "Votre information a été saisie. "
                "L'analyse algorithmique sera disponible après "
                "l'intégration du modèle."
            )


afficher_page()

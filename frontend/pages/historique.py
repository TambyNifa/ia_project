
"""Page de consultation de l'historique des analyses."""

import streamlit as st


def afficher_page():
    """Affiche la page d'historique des analyses."""

    # Titre principal de la page
    st.title("Historique des analyses")

    # Texte d'introduction
    st.write(
        """
        Retrouvez ici les informations précédemment soumises
        et les résultats de leurs analyses.
        """
    )

    # Tentative de récupération de l'historique (pas encore disponible)
    historique = recuperer_historique()

    if historique:
        # --- Cas futur : des données existent ---
        # On affiche un tableau simple (à personnaliser selon les champs)
        st.success(f"{len(historique)} analyse(s) trouvée(s).")
        st.dataframe(historique, use_container_width=True)
    else:
        # --- Cas actuel : aucune donnée disponible ---
        st.info(
            "L'historique sera disponible lorsque le mécanisme "
            "d'enregistrement et de consultation des analyses "
            "sera intégré."
        )


# Point d'entrée : affiche la page dès que le module est exécuté
afficher_page()

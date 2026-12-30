"""Page d'analyse d'une information dans TENA AI."""

import streamlit as st

from frontend.api_client import APIClientError, predict_text


def afficher_page() -> None:
    """Affiche le formulaire et le résultat renvoyé par l'API."""
    st.title("Nouvelle analyse")
    st.write(
        "Soumettez un texte pour obtenir une estimation algorithmique "
        "de sa fiabilité."
    )
    st.warning(
        "Les résultats sont des estimations algorithmiques. "
        "Ils ne constituent pas une vérification factuelle."
    )

    with st.form("formulaire_analyse"):
        texte_information = st.text_area(
            "Texte à analyser",
            placeholder="Saisissez ou collez ici l'information...",
            height=220,
            max_chars=10_000,
        )
        soumettre = st.form_submit_button(
            "Analyser",
            type="primary",
            use_container_width=True,
        )

    if not soumettre:
        return
    if not texte_information.strip():
        st.warning("Veuillez saisir un texte avant de lancer l'analyse.")
        return

    try:
        with st.spinner("Analyse en cours..."):
            result = predict_text(texte_information)
    except APIClientError as error:
        st.error(f"Analyse indisponible : {error}")
        return

    st.divider()
    st.subheader("Résultat")
    st.success(f"Classe prédite : **{result.prediction}**")
    st.caption(f"Version du modèle : {result.model_version}")

    first_column, second_column = st.columns(2)
    for column, label in zip(
        (first_column, second_column),
        ("PROBABLEMENT_FIABLE", "SUSPECT"),
    ):
        score = result.scores[label]
        column.metric(label, f"{score:.1%}")
        column.progress(
            round(score * 100),
            text=f"Score {label}",
        )

    st.warning(result.warning)


afficher_page()

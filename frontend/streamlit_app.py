
"""Interface Streamlit de TENA AI."""

from pathlib import Path

import streamlit as st


# Configuration de l'application
st.set_page_config(
    page_title="TENA AI | Analyse de fiabilité",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Chargement du fichier CSS
def charger_css():
    chemin_css = Path(__file__).parent / "styles" / "style.css"

    with open(chemin_css, encoding="utf-8") as fichier:
        st.markdown(
            f"<style>{fichier.read()}</style>",
            unsafe_allow_html=True,
        )


charger_css()


# Barre latérale et navigation
with st.sidebar:
    st.markdown("## 🔎 TENA AI")
    st.caption("Analyse de fiabilité de l'information")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["Accueil", "Analyser une information", "À propos"],
    )

    st.markdown("---")
    st.caption("Projet académique — Madagascar")


# Page d'accueil
if page == "Accueil":
    st.markdown(
        """
        <div class="tena-hero">
            <div class="tena-eyebrow">
                SYSTÈME D'ANALYSE DE L'INFORMATION
            </div>
            <h1>Bienvenue sur TENA AI</h1>
            <p>
                Un système d'aide à l'analyse de la fiabilité
                d'informations potentiellement trompeuses dans
                le contexte de Madagascar.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.subheader("Présentation du système")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="tena-card">
                <h3>🔎 Analyse textuelle</h3>
                <p>
                    Examiner le contenu d'une information
                    soumise par l'utilisateur.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="tena-card">
                <h3>🤖 Estimation algorithmique</h3>
                <p>
                    Exploiter des modèles d'apprentissage
                    automatique pour produire une estimation.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="tena-card">
                <h3>🇲🇬 Contexte malgache</h3>
                <p>
                    Prendre en considération les particularités
                    linguistiques du contexte de Madagascar.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    st.markdown(
        """
        <div class="tena-note">
            <strong>Important :</strong>
            Les résultats fournis par TENA AI sont des estimations
            algorithmiques. Ils ne constituent pas une vérification
            factuelle et ne déterminent pas définitivement la vérité
            ou la fausseté d'une information.
        </div>
        """,
        unsafe_allow_html=True,
    )


# Page d'analyse
elif page == "Analyser une information":
    st.title("Analyser une information")

    st.info(
        "Cette fonctionnalité sera développée progressivement. "
        "L'analyse réelle sera intégrée lorsque l'API et le modèle "
        "seront disponibles."
    )


# Page de présentation
elif page == "À propos":
    st.title("À propos de TENA AI")

    st.write(
        """
        TENA AI est un projet académique qui vise à développer
        un système d'aide à l'analyse de la fiabilité d'informations
        potentiellement trompeuses dans le contexte de Madagascar.
        """
    )

    st.warning(
        "TENA AI fournit des estimations algorithmiques et ne remplace "
        "pas une vérification effectuée à partir de sources fiables."
    )

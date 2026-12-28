
"""Page d'accueil de TENA AI."""

import streamlit as st


def afficher_page():
    """Affiche la page d'accueil."""

    # En-tête de bienvenue
    st.markdown(
        """
        <div class="accueil-entete">
            <div class="accueil-surtitre">
                PLATEFORME D'ANALYSE INTELLIGENTE
            </div>
            <h1>Bienvenue sur TENA AI</h1>
            <p>
                Analysez la fiabilité des informations potentiellement
                trompeuses dans le contexte de Madagascar.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # Présentation du système
    st.markdown(
        """
        <div class="accueil-section-entete">
            <h2>Présentation du système</h2>
            <p>Découvrez les principales capacités de TENA AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # Cartes de présentation
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown(
            """
            <div class="accueil-carte">
                <div class="accueil-icone icone-bleue">⌕</div>
                <h3>Analyse textuelle</h3>
                <p>
                    Examiner le contenu d'une information
                    soumise par l'utilisateur.
                </p>
                <div class="accueil-carte-pied">
                    Analyse du contenu
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="accueil-carte">
                <div class="accueil-icone icone-violette">✧</div>
                <h3>Estimation algorithmique</h3>
                <p>
                    Exploiter des modèles d'apprentissage
                    automatique pour produire une estimation.
                </p>
                <div class="accueil-carte-pied">
                    Intelligence artificielle
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="accueil-carte">
                <div class="accueil-icone icone-verte">◎</div>
                <h3>Contexte malgache</h3>
                <p>
                    Prendre en considération les particularités
                    linguistiques du contexte de Madagascar.
                </p>
                <div class="accueil-carte-pied">
                    Contexte linguistique
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # Accès à la fonctionnalité d'analyse
    st.markdown(
        """
        <div class="accueil-action">
            <div>
                <h3>Prêt à analyser une information ?</h3>
                <p>
                    Accédez à l'espace d'analyse pour soumettre
                    un nouveau contenu.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.page_link(
        "pages/analyse.py",
        label="Commencer une analyse",
        icon=":material/search:",
        use_container_width=True,
    )

    st.write("")

    # Avertissement
    st.markdown(
        """
        <div class="accueil-avertissement">
            <div class="accueil-avertissement-titre">
                Information importante
            </div>
            <p>
                Les résultats fournis par TENA AI sont des estimations
                algorithmiques. Ils ne constituent pas une vérification
                factuelle et ne déterminent pas définitivement la vérité
                ou la fausseté d'une information.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


afficher_page()

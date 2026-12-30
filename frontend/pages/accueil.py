"""Page d'accueil de TENA AI.

Ce module définit la page d'accueil de la plateforme TENA AI.
Il utilise Streamlit pour afficher une interface de présentation :
- un en-tête de bienvenue ;
- une section de présentation des capacités ;
- trois cartes descriptives (colonnes) ;
- un bloc d'appel à l'action vers la page d'analyse ;
- un avertissement sur la nature des résultats.
"""

import streamlit as st  # Framework d'interface web


def afficher_page():
    """Affiche la page d'accueil de TENA AI."""

    # ------------------------------------------------------------------
    # 1. EN-TÊTE DE BIENVENUE
    # ------------------------------------------------------------------
    # On utilise `st.markdown` avec `unsafe_allow_html=True` pour injecter
    # du HTML/CSS personnalisé (classes CSS définies ailleurs dans le projet).
    st.markdown(
        """
        <div class="accueil-entete">
            <!-- Surtitre affiché au-dessus du titre principal -->
            <div class="accueil-surtitre">
                PLATEFORME D'ANALYSE INTELLIGENTE
            </div>

            <!-- Titre principal de la page -->
            <h1>Bienvenue sur TENA AI</h1>

            <!-- Description courte de la mission de la plateforme -->
            <p>
                Analysez la fiabilité des informations potentiellement
                trompeuses dans le contexte de Madagascar.
            </p>
        </div>
        """,
        unsafe_allow_html=True,  # Autorise l'interprétation du HTML
    )

    # Espace vertical vide pour aérer la mise en page
    st.write("")

    # ------------------------------------------------------------------
    # 2. PRÉSENTATION DU SYSTÈME
    # ------------------------------------------------------------------
    # Titre de section + sous-titre explicatif
    st.markdown(
        """
        <div class="accueil-section-entete">
            <h2>Présentation du système</h2>
            <p>Découvrez les principales capacités de TENA AI.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Espace vertical vide
    st.write("")

    # ------------------------------------------------------------------
    # 3. CARTES DE PRÉSENTATION (3 colonnes)
    # ------------------------------------------------------------------
    # Création de trois colonnes de largeur égale avec un espacement moyen.
    # Chaque colonne contient une carte HTML décrivant une capacité.
    col1, col2, col3 = st.columns(3, gap="medium")

    # --- Carte 1 : Analyse textuelle ---
    with col1:
        st.markdown(
            """
            <div class="accueil-carte">
                <!-- Icône décorative (loupe) avec classe de couleur bleue -->
                <div class="accueil-icone icone-bleue">⌕</div>
                <h3>Analyse textuelle</h3>
                <p>
                    Examiner le contenu d'une information
                    soumise par l'utilisateur.
                </p>
                <!-- Pied de carte : résumé court de la capacité -->
                <div class="accueil-carte-pied">
                    Analyse du contenu
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Carte 2 : Estimation algorithmique ---
    with col2:
        st.markdown(
            """
            <div class="accueil-carte">
                <!-- Icône décorative (étoile) avec classe de couleur violette -->
                <div class="accueil-icone icone-violette">✧</div>
                <h3>Estimation algorithmique</h3>
                <p>
                    Exploiter des modèles d'apprentissage
                    automatique pour produire une estimation.
                </p>
                <!-- Pied de carte : domaine associé -->
                <div class="accueil-carte-pied">
                    Intelligence artificielle
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Carte 3 : Contexte malgache ---
    with col3:
        st.markdown(
            """
            <div class="accueil-carte">
                <!-- Icône décorative (cercle) avec classe de couleur verte -->
                <div class="accueil-icone icone-verte">◎</div>
                <h3>Contexte malgache</h3>
                <p>
                    Prendre en considération les particularités
                    linguistiques du contexte de Madagascar.
                </p>
                <!-- Pied de carte : spécificité linguistique -->
                <div class="accueil-carte-pied">
                    Contexte linguistique
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Espace vertical vide après les cartes
    st.write("")

    # ------------------------------------------------------------------
    # 4. APPEL À L'ACTION (accès à la page d'analyse)
    # ------------------------------------------------------------------
    # Bloc HTML présentant une invitation à passer à l'analyse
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

    # Lien de navigation Streamlit vers la page d'analyse.
    # - "pages/analyse.py" : chemin relatif dans le dossier du projet.
    # - icon : icône Material intégrée.
    # - use_container_width : le bouton occupe toute la largeur disponible.
    st.page_link(
        "pages/analyse.py",
        label="Commencer une analyse",
        icon=":material/search:",
        use_container_width=True,
    )

    # Espace vertical vide avant l'avertissement
    st.write("")

    # ------------------------------------------------------------------
    # 5. AVERTISSEMENT / MENTION LÉGALE
    # ------------------------------------------------------------------
    # Bloc HTML rappelant les limites des résultats fournis
    st.markdown(
        """
        <div class="accueil-avertissement">
            <!-- Titre du bloc d'avertissement -->
            <div class="accueil-avertissement-titre">
                Information importante
            </div>

            <!-- Texte explicatif sur la nature algorithmique des résultats -->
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


# Point d'entrée : affiche la page dès que le module est exécuté
afficher_page()
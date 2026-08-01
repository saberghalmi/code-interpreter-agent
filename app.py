import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

# ------------------------------------------------------------------
# Configuration de la page
# ------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="Data Insight Agent | Professional Analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# CSS — Thème professionnel sombre / expert
# ------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Fond principal */
    .stApp {
        background: #0B0F19;
        color: #E2E8F0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #111827 !important;
        border-right: 1px solid #1F2937;
    }
    section[data-testid="stSidebar"] * {
        color: #E5E7EB !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stToggle label {
        color: #9CA3AF !important;
        font-size: 0.85rem;
        font-weight: 500;
    }

    /* Header professionnel */
    .hero {
        background: linear-gradient(135deg, #111827 0%, #1E293B 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .hero-left {
        display: flex;
        flex-direction: column;
        gap: 0.35rem;
    }
    .main-header {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .sub-header {
        color: #94A3B8;
        font-size: 0.95rem;
        margin: 0;
        font-weight: 400;
    }
    .badge {
        background: #1E293B;
        border: 1px solid #334155;
        color: #38BDF8;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.35rem 0.75rem;
        border-radius: 6px;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    /* Cartes statistiques */
    .stat-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 10px;
        padding: 1.15rem 1rem;
        text-align: center;
        transition: border-color 0.2s ease;
    }
    .stat-card:hover {
        border-color: #334155;
    }
    .stat-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #F1F5F9;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 0.25rem;
    }
    .stat-label {
        font-size: 0.72rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
    }

    /* Zone de réponse */
    .answer-box {
        background: #0F172A;
        border: 1px solid #1E293B;
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 1.15rem 1.35rem;
        margin-top: 0.6rem;
        font-size: 0.95rem;
        line-height: 1.6;
        color: #E2E8F0;
    }

    /* Historique */
    .history-item {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 8px;
        padding: 0.9rem 1.15rem;
        margin-bottom: 0.65rem;
    }
    .history-item b {
        color: #94A3B8;
        font-weight: 600;
    }

    /* File uploader */
    div[data-testid="stFileUploader"] {
        border: 1.5px dashed #334155;
        border-radius: 10px;
        padding: 1.4rem;
        background: #0F172A;
    }
    div[data-testid="stFileUploader"]:hover {
        border-color: #475569;
    }

    /* Boutons */
    .stButton > button, .stFormSubmitButton > button {
        background: #0EA5E9 !important;
        color: #0B0F19 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.25rem !important;
        font-size: 0.9rem !important;
        transition: all 0.15s ease !important;
        box-shadow: none !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #38BDF8 !important;
        transform: none;
    }

    /* Expanders */
    .streamlit-expanderHeader {
        background: #111827 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        color: #E2E8F0 !important;
        border: 1px solid #1F2937 !important;
    }

    /* Input */
    .stTextInput > div > div > input {
        background: #0F172A !important;
        border: 1px solid #1F2937 !important;
        color: #F1F5F9 !important;
        border-radius: 8px !important;
    }

    /* Divider */
    hr {
        border-color: #1F2937 !important;
    }

    /* Titres de section */
    h2, h3 {
        color: #F1F5F9 !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }

    /* Dataframe */
    .stDataFrame {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Info / warning */
    .stAlert {
        background: #111827 !important;
        border: 1px solid #1F2937 !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="hero-left">
        <p class="main-header">Data Insight Agent</p>
        <p class="sub-header">Analyse de données en langage naturel — CSV → Insights instantanés</p>
    </div>
    <div class="badge">Professional Edition</div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Sidebar — paramètres
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Configuration")
    st.caption("Paramètres du modèle et de l’agent")

    model_name = st.selectbox(
        "Modèle Gemini",
        ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-pro-latest"],
        index=0,
        help="Flash-Lite offre le quota gratuit le plus généreux.",
    )

    temperature = st.slider(
        "Température",
        min_value=0.0, max_value=1.0, value=0.0, step=0.1,
        help="0 = réponses précises et déterministes · 1 = plus créatives",
    )

    verbose_mode = st.toggle("Logs détaillés de l’agent", value=False)

    st.divider()
    st.markdown("**Conseils d’utilisation**")
    st.caption("• Posez des questions précises et contextualisées")
    st.caption("• Exemple : « Quelle est la moyenne de la colonne Age ? »")
    st.caption("• Les données restent locales à la session")
    st.divider()
    st.caption("Data Insight Agent · Expert Edition")

# ------------------------------------------------------------------
# État de session
# ------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ------------------------------------------------------------------
# Upload
# ------------------------------------------------------------------
fichier = st.file_uploader("Importer un fichier CSV", type=["csv"])

if fichier is not None:
    if st.session_state.current_file != fichier.name:
        st.session_state.current_file = fichier.name
        st.session_state.history = []
        st.session_state.agent = None

    df = pd.read_csv(fichier)

    # ---- Statistiques rapides ----
    st.markdown("### Vue d’ensemble")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{df.shape[0]:,}</div>
                <div class="stat-label">Lignes</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{df.shape[1]}</div>
                <div class="stat-label">Colonnes</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        n_missing = int(df.isna().sum().sum())
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{n_missing:,}</div>
                <div class="stat-label">Valeurs manquantes</div>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        n_num = df.select_dtypes(include="number").shape[1]
        st.markdown(f"""
            <div class="stat-card">
                <div class="stat-value">{n_num}</div>
                <div class="stat-label">Colonnes numériques</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    with st.expander("Aperçu des données", expanded=True):
        st.dataframe(df, use_container_width=True, height=320)

    with st.expander("Statistiques descriptives"):
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.divider()

    # ---- Agent ----
    if st.session_state.agent is None:
        with st.spinner("Initialisation de l’agent d’analyse…"):
            llm = ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
            st.session_state.agent = create_pandas_dataframe_agent(
                llm,
                df,
                verbose=verbose_mode,
                allow_dangerous_code=True,
                handle_parsing_errors=True,
                agent_type="tool-calling",
                max_iterations=15,
            )

    # ---- Zone de question ----
    st.markdown("### Interrogation des données")

    with st.form(key="question_form", clear_on_submit=True):
        question = st.text_input(
            "Question",
            placeholder="Ex. : Quelle est la moyenne de la colonne X ? Quelles sont les corrélations les plus fortes ?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Analyser", use_container_width=True)

    if submitted:
        if question.strip():
            with st.spinner("Analyse en cours…"):
                try:
                    reponse = st.session_state.agent.invoke(question)
                    output = reponse["output"]

                    if isinstance(output, list):
                        texte = ""
                        for bloc in output:
                            if isinstance(bloc, dict) and bloc.get("type") == "text":
                                texte += bloc.get("text", "")
                        output = texte if texte else str(output)

                    st.session_state.history.insert(0, {
                        "question": question,
                        "reponse": output,
                        "erreur": False
                    })
                except Exception as e:
                    st.session_state.history.insert(0, {
                        "question": question,
                        "reponse": str(e),
                        "erreur": True
                    })
        else:
            st.warning("Veuillez saisir une question.")

    # ---- Dernière réponse ----
    if st.session_state.history:
        derniere = st.session_state.history[0]
        if derniere["erreur"]:
            st.error(f"Erreur d’analyse : {derniere['reponse']}")
        else:
            st.markdown("**Résultat**")
            st.markdown(f'<div class="answer-box">{derniere["reponse"]}</div>', unsafe_allow_html=True)

    # ---- Historique ----
    if len(st.session_state.history) > 1:
        st.divider()
        st.markdown("### Historique")
        for item in st.session_state.history[1:]:
            icon = "⚠" if item["erreur"] else "→"
            st.markdown(f"""
                <div class="history-item">
                    <b>{icon} Question :</b> {item['question']}<br>
                    <b>Réponse :</b> {item['reponse']}
                </div>
            """, unsafe_allow_html=True)

else:
    st.info("Importez un fichier CSV pour commencer l’analyse.")
    st.session_state.current_file = None
    st.session_state.agent = None
    st.session_state.history = []
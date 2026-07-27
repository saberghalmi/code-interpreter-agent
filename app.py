import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

# ------------------------------------------------------------------
# Configuration générale de la page
# ------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="Data Insight Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# CSS custom — thème coloré / startup
# ------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #fdf2ff 0%, #f0f7ff 50%, #fff9f0 100%);
    }

    .hero {
        background: linear-gradient(120deg, #7C3AED 0%, #EC4899 50%, #F59E0B 100%);
        border-radius: 20px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 30px rgba(124, 58, 237, 0.25);
    }
    .main-header {
        font-size: 2.4rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #f5e9ff;
        font-size: 1.02rem;
        margin-top: 0;
        font-weight: 400;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #7C3AED 0%, #4C1D95 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #ffffff !important;
    }

    .stat-card {
        background: #ffffff;
        border-radius: 16px;
        padding: 1.1rem 1rem;
        text-align: center;
        box-shadow: 0 4px 14px rgba(124, 58, 237, 0.12);
        border-top: 4px solid #EC4899;
    }
    .stat-card.c2 { border-top-color: #7C3AED; }
    .stat-card.c3 { border-top-color: #F59E0B; }
    .stat-card.c4 { border-top-color: #10B981; }

    .stat-value {
        font-size: 1.7rem;
        font-weight: 800;
        background: linear-gradient(90deg, #7C3AED, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .stat-label {
        font-size: 0.75rem;
        color: #6b7280;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
    }

    .answer-box {
        background: linear-gradient(120deg, #fdf4ff, #fff0f7);
        border: 2px solid #EC4899;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        margin-top: 0.5rem;
        box-shadow: 0 4px 14px rgba(236, 72, 153, 0.15);
    }
    .history-item {
        background: #ffffff;
        border-left: 4px solid #7C3AED;
        border-radius: 10px;
        padding: 0.8rem 1.1rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }

    div[data-testid="stFileUploader"] {
        border: 3px dashed #EC4899;
        border-radius: 16px;
        padding: 1.2rem;
        background-color: #fff5fa;
    }

    .stButton > button, .stFormSubmitButton > button {
        background: linear-gradient(90deg, #7C3AED, #EC4899) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.6rem 1.2rem !important;
        box-shadow: 0 4px 14px rgba(124, 58, 237, 0.3) !important;
        transition: transform 0.15s ease;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        transform: translateY(-2px);
    }

    .streamlit-expanderHeader {
        background-color: #ffffff;
        border-radius: 10px;
        font-weight: 600;
        color: #7C3AED;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <p class="main-header">🤖✨ Data Insight Agent</p>
    <p class="sub-header">Uploadez un fichier CSV et interrogez vos données en langage naturel —
    notes, sport, santé, finance, ou tout autre domaine 🚀</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Sidebar — paramètres
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Paramètres")

    model_name = st.selectbox(
        "Modèle",
        ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-pro-latest"],
        index=0,
        help="Choisissez le modèle utilisé par l'agent. Flash-Lite a le quota gratuit le plus généreux.",
    )

    temperature = st.slider(
        "Température",
        min_value=0.0, max_value=1.0, value=0.0, step=0.1,
        help="0 = réponses précises et déterministes, 1 = réponses plus créatives.",
    )

    verbose_mode = st.toggle("Mode verbeux (logs agent)", value=False)

    st.divider()
    st.caption("💡 Astuce : posez des questions claires, ex. « Quelle est la moyenne de la colonne Age ? »")
    st.caption("🔒 Vos données restent locales à cette session.")

# ------------------------------------------------------------------
# Initialisation de l'état de session
# ------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []
if "agent" not in st.session_state:
    st.session_state.agent = None
if "current_file" not in st.session_state:
    st.session_state.current_file = None

# ------------------------------------------------------------------
# Upload du fichier
# ------------------------------------------------------------------
fichier = st.file_uploader("📂 Choisissez votre fichier CSV", type=["csv"])

if fichier is not None:
    # Recharge le dataframe et recrée l'agent si un nouveau fichier est uploadé
    if st.session_state.current_file != fichier.name:
        st.session_state.current_file = fichier.name
        st.session_state.history = []
        st.session_state.agent = None

    df = pd.read_csv(fichier)

    # ---- Section aperçu + statistiques rapides ----
    st.subheader("📊 Aperçu des données")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="stat-card"><div class="stat-value">{df.shape[0]}</div>
                    <div class="stat-label">Lignes</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="stat-card c2"><div class="stat-value">{df.shape[1]}</div>
                    <div class="stat-label">Colonnes</div></div>""", unsafe_allow_html=True)
    with col3:
        n_missing = int(df.isna().sum().sum())
        st.markdown(f"""<div class="stat-card c3"><div class="stat-value">{n_missing}</div>
                    <div class="stat-label">Valeurs manquantes</div></div>""", unsafe_allow_html=True)
    with col4:
        n_num = df.select_dtypes(include="number").shape[1]
        st.markdown(f"""<div class="stat-card c4"><div class="stat-value">{n_num}</div>
                    <div class="stat-label">Colonnes numériques</div></div>""", unsafe_allow_html=True)

    st.write("")
    with st.expander("🔍 Voir les données complètes", expanded=True):
        st.dataframe(df, use_container_width=True)

    with st.expander("📈 Statistiques descriptives"):
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.divider()

    # ---- Création de l'agent (une seule fois par fichier) ----
    if st.session_state.agent is None:
        with st.spinner("Initialisation de l'agent..."):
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
    st.subheader("💬 Posez votre question")

    with st.form(key="question_form", clear_on_submit=True):
        question = st.text_input(
            "Votre question :",
            placeholder="Ex : Quelle est la moyenne de la colonne X ?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Envoyer 🚀", use_container_width=True)

    if submitted:
        if question.strip():
            with st.spinner("🧠 L'agent analyse vos données..."):
                try:
                    reponse = st.session_state.agent.invoke(question)
                    output = reponse["output"]

                    # Si la sortie est une liste de blocs (format tool-calling), on extrait juste le texte
                    if isinstance(output, list):
                        texte = ""
                        for bloc in output:
                            if isinstance(bloc, dict) and bloc.get("type") == "text":
                                texte += bloc.get("text", "")
                        output = texte if texte else str(output)

                    st.session_state.history.insert(0, {"question": question, "reponse": output, "erreur": False})
                except Exception as e:
                    st.session_state.history.insert(0, {"question": question, "reponse": str(e), "erreur": True})
        else:
            st.warning("⚠️ Écrivez une question d'abord !")

    # ---- Affichage de la dernière réponse en avant ----
    if st.session_state.history:
        derniere = st.session_state.history[0]
        if derniere["erreur"]:
            st.error(f"Erreur lors de l'analyse : {derniere['reponse']}")
        else:
            st.markdown("**✅ Réponse :**")
            st.markdown(f'<div class="answer-box">{derniere["reponse"]}</div>', unsafe_allow_html=True)

    # ---- Historique ----
    if len(st.session_state.history) > 1:
        st.divider()
        st.subheader("🕓 Historique des questions")
        for item in st.session_state.history[1:]:
            icon = "❌" if item["erreur"] else "✅"
            st.markdown(f"""
                <div class="history-item">
                    <b>{icon} Q :</b> {item['question']}<br>
                    <b>R :</b> {item['reponse']}
                </div>
            """, unsafe_allow_html=True)

else:
    st.info("👆 Uploadez un fichier CSV pour commencer (n'importe quel domaine : notes, sport, santé, finance...)")
    st.session_state.current_file = None
    st.session_state.agent = None
    st.session_state.history = []

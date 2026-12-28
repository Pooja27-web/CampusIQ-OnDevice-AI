
import streamlit as st
import pandas as pd
import requests
import psutil
from pathlib import Path

from rag_engine import LocalRAG, MODEL_NAME

# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CampusIQ | Campus Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"

DOCUMENT_NAMES = {
    "aicte_curriculum.pdf": "AICTE Model Curriculum",
    "codingpro_brochure.pdf": "Coding Pro — Training Programme"
}

# ==========================================
# LIGHT THEME DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: #FFFFFF;
    color: #172033;
}

[data-testid="stSidebar"] {
    background: #F7F8FC;
    border-right: 1px solid #E5E7EB;
}

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

#MainMenu, footer {
    visibility: hidden;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #172554;
}

.brand-subtitle {
    font-size: 11px;
    color: #64748B;
    letter-spacing: 1.8px;
    margin-bottom: 24px;
}

.hero {
    background: linear-gradient(
        120deg, #F1F5FF, #FFFFFF
    );
    border: 1px solid #E0E7FF;
    border-radius: 24px;
    padding: 40px;
    margin: 20px 0 28px;
}

.hero-label {
    color: #4338CA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #172554;
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.6px;
    line-height: 1.2;
    margin: 15px 0;
}

.hero-description {
    color: #64748B;
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
}

.status {
    background: #ECFDF5;
    color: #047857;
    border: 1px solid #D1FAE5;
    border-radius: 10px;
    padding: 12px;
    font-size: 13px;
    font-weight: 600;
}

.section-label {
    font-size: 11px;
    letter-spacing: 1.5px;
    color: #64748B;
    font-weight: 700;
    margin-bottom: 12px;
}

.stButton > button {
    border-radius: 12px;
    min-height: 48px;
    font-weight: 500;
}

.stButton > button:hover {
    border-color: #4338CA;
    color: #4338CA;
}

[data-testid="stChatMessage"] {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 18px;
    margin-bottom: 16px;
}

[data-testid="stMetric"] {
    border: 1px solid #E2E8F0;
    background: #FFFFFF;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    font-size: 25px;
}

[data-testid="stExpander"] {
    border: 1px solid #E2E8F0;
    border-radius: 12px;
}

[data-testid="stChatInput"] {
    border-radius: 16px;
}

h1, h2, h3 {
    color: #172554;
    letter-spacing: -0.7px;
}

.footer-note {
    text-align: center;
    color: #94A3B8;
    font-size: 12px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD LOCAL RAG ENGINE
# ==========================================

@st.cache_resource
def load_engine():
    return LocalRAG()


try:
    engine = load_engine()
except Exception as error:
    st.error(f"Unable to initialize knowledge base: {error}")
    st.stop()

# ==========================================
# SESSION STATE
# ==========================================

if "campus_history" not in st.session_state:
    st.session_state.campus_history = []

if "campus_pending" not in st.session_state:
    st.session_state.campus_pending = None

# ==========================================
# CHECK LOCAL MODEL
# ==========================================

def check_model():

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=3
        )

        response.raise_for_status()

        models = [
            model["name"]
            for model in response.json().get("models", [])
        ]

        return MODEL_NAME in models

    except requests.RequestException:
        return False


connected = check_model()

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="brand">✦ CampusIQ</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-subtitle">'
        'CAMPUS INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "＋ New conversation",
        type="primary",
        use_container_width=True
    ):
        st.session_state.campus_history = []
        st.session_state.campus_pending = None
        st.rerun()

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "AI Assistant",
            "Knowledge Base",
            "Performance Analytics",
            "System Settings"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("KNOWLEDGE SOURCE")

    documents = engine.get_documents()

    default_index = (
        documents.index("codingpro_brochure.pdf")
        if "codingpro_brochure.pdf" in documents
        else 0
    )

    document = st.selectbox(
        "Select document",
        documents,
        index=default_index,
        format_func=lambda name: DOCUMENT_NAMES.get(
            name, name
        )
    )

    with st.expander("Advanced retrieval settings"):

        retrieval_mode = st.radio(
            "Retrieval configuration",
            ["optimized", "baseline"],
            format_func=str.capitalize
        )

        st.caption(
            "Optimized retrieval removes common stopwords "
            "before BM25 scoring."
        )

    st.divider()

    st.caption("LOCAL INFRASTRUCTURE")

    if connected:

        st.markdown(
            '<div class="status">'
            '● Local model connected'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.error("Local model disconnected")

    st.write("")

    st.caption("Qwen2.5 · 1.5B parameters")
    st.caption("BM25 retrieval · Ollama")
    st.caption("No cloud model required")

    st.divider()

    st.caption("Developed by Poojashree H")
    st.caption("Reducate.ai Internship Assignment")
    st.caption("Research prototype · v1.0")

# ==========================================
# PAGE 1: AI ASSISTANT
# ==========================================

if page == "AI Assistant":

    st.caption("WORKSPACE / AI ASSISTANT")

    if not st.session_state.campus_history:

        st.markdown("""
        <div class="hero">
            <div class="hero-label">
                ON-DEVICE CAMPUS INTELLIGENCE
            </div>
            <div class="hero-title">
                Empowering smarter<br>academic decisions.
            </div>
            <div class="hero-description">
                Discover academic information, explore
                training programmes and access institutional
                knowledge through a private, locally hosted
                AI assistant.
            </div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Knowledge sources",
            len(documents)
        )

        c2.metric(
            "Indexed passages",
            len(engine.chunks)
        )

        c3.metric(
            "Model parameters",
            "1.5B"
        )

        st.write("")

        st.markdown(
            '<div class="section-label">'
            'EXPLORE YOUR KNOWLEDGE BASE'
            '</div>',
            unsafe_allow_html=True
        )

        if document == "codingpro_brochure.pdf":

            suggestions = [
                "What training programme is offered?",
                "What skills are covered in the programme?",
                "Who is the training programme designed for?",
                "What topics are included in QA automation?"
            ]

        else:

            suggestions = [
                "What is the duration of the induction programme?",
                "How many credits are allocated to the internship?",
                "What is the purpose of summer internships?",
                "What are the professional electives?"
            ]

        left, right = st.columns(2)

        for i, suggestion in enumerate(suggestions):

            column = left if i % 2 == 0 else right

            with column:

                if st.button(
                    suggestion,
                    key=f"campus_suggestion_{i}",
                    use_container_width=True
                ):
                    st.session_state.campus_pending = suggestion

        st.caption(
            "Answers are grounded in the selected document. "
            "Unsupported questions should be rejected."
        )

    # Conversation history

    for item in st.session_state.campus_history:

        with st.chat_message("user"):
            st.markdown(item["question"])

        with st.chat_message("assistant"):

            result = item["result"]

            st.caption(
                "CampusIQ · "
                + DOCUMENT_NAMES.get(
                    item["document"],
                    item["document"]
                )
            )

            st.markdown(result["answer"])

            with st.expander("Retrieved source evidence"):

                if not result["sources"]:

                    st.info(
                        "No relevant passages were retrieved."
                    )

                for i, source in enumerate(
                    result["sources"], 1
                ):

                    st.markdown(
                        f"**Source {i} | PDF Page "
                        f"{source['page_number']}**"
                    )

                    st.caption(
                        f"BM25 relevance score: "
                        f"{source['score']:.2f}"
                    )

                    st.write(source["text"])
                    st.divider()

                st.caption(
                    "Retrieved passages are evidence candidates. "
                    "Verify that they support the answer."
                )

            with st.expander("Inference details"):

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Response time",
                    f"{result['response_time']}s"
                )

                m2.metric(
                    "System RAM",
                    f"{result['system_ram_percent']}%"
                )

                m3.metric(
                    "Retrieved passages",
                    len(result["sources"])
                )

                st.caption(
                    f"Model: {result['model']} | "
                    f"Retrieval: {result['mode']}"
                )

    # Question input

    typed_question = st.chat_input(
        "Ask about your selected knowledge source..."
    )

    question = (
        typed_question
        or st.session_state.campus_pending
    )

    if question and question.strip():

        st.session_state.campus_pending = None

        if not connected:

            st.error(
                "Please start Ollama before asking questions."
            )

        else:

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Retrieving evidence and generating locally..."
                ):

                    try:

                        result = engine.ask(
                            question.strip(),
                            document,
                            retrieval_mode
                        )

                        st.session_state.campus_history.append({
                            "question": question,
                            "document": document,
                            "result": result
                        })

                        st.rerun()

                    except requests.exceptions.Timeout:

                        st.error(
                            "Inference timed out. "
                            "Please try a shorter question."
                        )

                    except requests.exceptions.ConnectionError:

                        st.error(
                            "Unable to connect to Ollama."
                        )

                    except Exception as error:

                        st.error(f"Error: {error}")

    st.markdown("""
    <div class="footer-note">
        CampusIQ · Local inference · Evidence-driven answers
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# PAGE 2: KNOWLEDGE BASE
# ==========================================

elif page == "Knowledge Base":

    st.caption("WORKSPACE / KNOWLEDGE BASE")
    st.title("Institutional Knowledge Base")

    st.write(
        "Locally indexed academic and training resources."
    )

    c1, c2 = st.columns(2)

    c1.metric("Documents", len(documents))
    c2.metric("Indexed passages", len(engine.chunks))

    st.divider()

    for name in documents:

        chunks = engine.chunks[
            engine.chunks["document"] == name
        ]

        with st.container(border=True):

            st.subheader(
                DOCUMENT_NAMES.get(name, name)
            )

            if name == "aicte_curriculum.pdf":

                st.write(
                    "Academic curriculum, course structure, "
                    "credit distribution and internship guidelines."
                )

                st.caption(
                    "Primary formal evaluation document"
                )

            elif name == "codingpro_brochure.pdf":

                st.write(
                    "Company-specific training programme "
                    "and QA automation information."
                )

                st.caption(
                    "Company-focused demonstration document"
                )

            a, b = st.columns(2)

            a.metric(
                "Indexed pages",
                chunks["page_number"].nunique()
            )

            b.metric(
                "Text passages",
                len(chunks)
            )

            with st.expander("Preview document passages"):

                st.dataframe(
                    chunks[
                        ["page_number", "text"]
                    ].head(10),
                    use_container_width=True,
                    hide_index=True
                )

            pdf_path = BASE_DIR / "data" / name

            if pdf_path.exists():

                st.download_button(
                    "Download original PDF",
                    data=pdf_path.read_bytes(),
                    file_name=name,
                    mime="application/pdf",
                    key=f"download_{name}"
                )

# ==========================================
# PAGE 3: PERFORMANCE ANALYTICS
# ==========================================

elif page == "Performance Analytics":

    st.caption("WORKSPACE / PERFORMANCE")
    st.title("Model Performance Analytics")

    st.write(
        "Monitor the local system and compare "
        "retrieval configurations using actual test results."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Model parameters", "1.5B")

    c2.metric(
        "System RAM",
        f"{psutil.virtual_memory().percent}%"
    )

    c3.metric(
        "CPU usage",
        f"{psutil.cpu_percent(interval=0.2)}%"
    )

    st.divider()

    evaluation_path = (
        BASE_DIR
        / "evaluation"
        / "formal_evaluation_results.csv"
    )

    if evaluation_path.exists():

        df = pd.read_csv(evaluation_path)

        df = df.drop_duplicates(
            subset=["question_id", "mode"],
            keep="last"
        )

        successful = df[df["status"] == "success"]

        baseline = successful[
            successful["mode"] == "baseline"
        ]

        optimized = successful[
            successful["mode"] == "optimized"
        ]

        st.subheader("Evaluation progress")

        st.progress(
            min(len(successful) / 50, 1.0)
        )

        st.caption(
            f"{len(successful)} of 50 successful inference runs"
        )

        a, b = st.columns(2)

        a.metric(
            "Baseline completed",
            f"{len(baseline)}/25"
        )

        b.metric(
            "Optimized completed",
            f"{len(optimized)}/25"
        )

        common_ids = (
            set(baseline["question_id"])
            & set(optimized["question_id"])
        )

        matched = successful[
            successful["question_id"].isin(common_ids)
        ]

        if not matched.empty:

            st.subheader("Retrieval comparison")

            st.caption(
                f"Matched questions: {len(common_ids)} per mode"
            )

            summary = matched.groupby("mode").agg(
                average_response_seconds=(
                    "response_time", "mean"
                ),
                average_system_ram_percent=(
                    "system_ram_percent", "mean"
                )
            ).round(2)

            st.dataframe(
                summary,
                use_container_width=True
            )

            left, right = st.columns(2)

            with left:

                st.markdown("**Average response time (seconds)**")

                st.bar_chart(
                    summary["average_response_seconds"],
                    color="#4338CA"
                )

            with right:

                st.markdown("**Average system RAM (%)**")

                st.bar_chart(
                    summary["average_system_ram_percent"],
                    color="#64748B"
                )

        # Load graded evaluation if available

        graded_path = (
            BASE_DIR
            / "evaluation"
            / "graded_evaluation_results.csv"
        )

        if graded_path.exists():

            graded = pd.read_csv(graded_path)

            required_columns = {
                "question_id", "mode", "grade"
            }

            if required_columns.issubset(graded.columns):

                graded = graded.drop_duplicates(
                    subset=["question_id", "mode"],
                    keep="last"
                )

                graded = graded[
                    graded["question_id"].isin(common_ids)
                ]

                graded_baseline = set(
                    graded.loc[
                        graded["mode"] == "baseline",
                        "question_id"
                    ]
                )

                graded_optimized = set(
                    graded.loc[
                        graded["mode"] == "optimized",
                        "question_id"
                    ]
                )

                graded_common = (
                    graded_baseline & graded_optimized
                )

                graded = graded[
                    graded["question_id"].isin(graded_common)
                ].copy()

                if not graded.empty:

                    graded["correct"] = (
                        graded["grade"]
                        .astype(str)
                        .str.lower()
                        .eq("correct")
                    )

                    accuracy = (
                        graded.groupby("mode")["correct"]
                        .mean() * 100
                    )

                    st.subheader("Strict answer accuracy (%)")

                    st.caption(
                        f"Matched graded questions: "
                        f"{len(graded_common)} per mode"
                    )

                    st.bar_chart(accuracy)

        st.subheader("Evaluation records")

        st.dataframe(
            df[[
                "question_id",
                "difficulty",
                "mode",
                "response_time",
                "system_ram_percent",
                "status"
            ]],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Export evaluation results",
            data=df.to_csv(index=False),
            file_name="evaluation_results.csv",
            mime="text/csv"
        )

        st.caption(
            "Successful inference does not imply a correct "
            "answer. System RAM is not isolated model memory."
        )

    else:

        st.info(
            "Evaluation results have not been added."
        )

# ==========================================
# PAGE 4: SYSTEM SETTINGS
# ==========================================

elif page == "System Settings":

    st.caption("WORKSPACE / SYSTEM SETTINGS")
    st.title("Local AI Infrastructure")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Language model")

            st.write("**Model:** Qwen2.5 1.5B")
            st.write("**Runtime:** Ollama")
            st.write("**Endpoint:** localhost:11434")
            st.write("**Context window:** 2048 tokens")
            st.write("**Temperature:** 0.1")
            st.write("**Maximum output:** 150 tokens")

    with right:

        with st.container(border=True):

            st.subheader("Retrieval engine")

            st.write("**Algorithm:** BM25")
            st.write("**Chunk size:** 150 words")
            st.write("**Overlap:** 20 words")
            st.write("**Top-K:** 3 passages")
            st.write("**Optimization:** Stopword removal")
            st.write("**Index:** Local document chunks")

    st.subheader("Privacy and deployment")

    with st.container(border=True):

        st.write("✓ Local language model inference")
        st.write("✓ Local document storage")
        st.write("✓ No paid model APIs")
        st.write("✓ Session-based conversation history")

        st.caption(
            "Offline functionality must be verified "
            "with the internet disconnected."
        )

    st.subheader("About CampusIQ")

    st.write(
        "CampusIQ is an on-device document intelligence "
        "prototype developed for the Reducate.ai Data Science "
        "internship assignment."
    )

    st.write(
        "The prototype explores how universities can access "
        "academic and training information through lightweight "
        "local language models."
    )

    st.warning(
        "Research prototype, not an official Reducate.ai product. "
        "Generated answers may contain errors and should be "
        "verified against original documents."
    )

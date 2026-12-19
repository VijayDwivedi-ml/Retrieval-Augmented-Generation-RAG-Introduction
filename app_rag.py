"""
Streamlit MCQ Assessment + Class Dashboard
GenAI, Agentic AI & RAG 5-Day Course
"""
import json
import sqlite3
import uuid
from datetime import datetime

import pandas as pd
import streamlit as st

DB_PATH = "quiz_results.db"

# =============================================================================
# 25 MCQ QUESTIONS (5 per day, 5 days) — single & multi-select
# =============================================================================
QUESTIONS = [
    # ------------------------- DAY 1 -------------------------
    {
        "id": 1,
        "day": "Day 1: Foundations of GenAI & Agentic AI",
        "question": "What best describes the relationship between Generative AI, LLMs, and traditional ML?",
        "options": [
            "Generative AI, LLMs, and traditional ML are all identical",
            "Generative AI is the broad field of content-generation models; LLMs are a text-focused subset; traditional ML typically does predictive tasks",
            "LLMs are broader than GenAI and include traditional ML algorithms",
            "Traditional ML generates content just like LLMs",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "LLMs are a subset of Generative AI trained on text; traditional ML usually focuses on predictive tasks."
    },
    {
        "id": 2,
        "day": "Day 1: Foundations of GenAI & Agentic AI",
        "question": "How do token generation mechanics work in modern LLMs?",
        "options": [
            "LLMs generate whole sentences in one shot without probability scoring",
            "LLMs predict the next token autoregressively using probabilities from context; temperature and top-p control sampling",
            "Tokens are always whole words; temperature never affects output",
            "LLMs use rule-based lookup tables instead of probability distributions",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Autoregressive next-token prediction with temperature/top-p sampling is the core generation mechanism."
    },
    {
        "id": 3,
        "day": "Day 1: Foundations of GenAI & Agentic AI",
        "question": "Which of the following are known limitations of Generative AI? (select all that apply)",
        "options": [
            "Hallucinations (confidently false information)",
            "Context window limits",
            "Data privacy risks and latency/cost concerns",
            "Guaranteed 100% factual accuracy",
            "Lack of real-time grounding",
        ],
        "correct": [0, 1, 2, 4],
        "multi": True,
        "explanation": "GenAI can hallucinate, is limited by context window, has privacy/cost concerns, and lacks real-time grounding — but is not guaranteed 100% accurate."
    },
    {
        "id": 4,
        "day": "Day 1: Foundations of GenAI & Agentic AI",
        "question": "Which are components of an Agentic AI system? (select all that apply)",
        "options": [
            "Perception (receiving goals/inputs)",
            "Reasoning/planning loop",
            "Memory (short-term & long-term)",
            "Tool execution (APIs, DBs, code)",
            "Manual data entry by humans only",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "Agents combine perception, reasoning/planning, memory, and tool execution — they do not depend only on manual human input."
    },
    {
        "id": 5,
        "day": "Day 1: Foundations of GenAI & Agentic AI",
        "question": "What is the primary role of the reasoning/planning loop in an AI agent?",
        "options": [
            "Randomly choose outputs",
            "Decompose complex tasks into steps and decide the next action",
            "Replace the LLM with traditional ML",
            "Only log errors",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "The reasoning/planning loop decomposes tasks and decides the next action based on observations."
    },
    # ------------------------- DAY 2 -------------------------
    {
        "id": 6,
        "day": "Day 2: Prompt Engineering",
        "question": "Which are core components of prompt architecture for reliable LLM behavior? (select all that apply)",
        "options": [
            "System instructions / role",
            "Contextual grounding (data/documents)",
            "Explicit constraints (tone, length, safety)",
            "Output format instructions",
            "Random noise injection",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "System instructions, grounding, constraints, and output format are core components. Random noise is not."
    },
    {
        "id": 7,
        "day": "Day 2: Prompt Engineering",
        "question": "What does few-shot prompting provide to the LLM?",
        "options": [
            "2-5 input-output examples to demonstrate pattern/format",
            "Permanent changes to model weights",
            "A replacement for the system prompt",
            "A way to bypass tokenization",
        ],
        "correct": [0],
        "multi": False,
        "explanation": "Few-shot provides a handful of input-output examples inside the prompt to guide pattern/format."
    },
    {
        "id": 8,
        "day": "Day 2: Prompt Engineering",
        "question": "Which practices help enforce deterministic JSON output? (select all that apply)",
        "options": [
            "Explicit schema definitions in the prompt",
            "Few-shot JSON examples",
            "Low temperature (0 or 0.1)",
            "Programmatic validation/parsing with retry",
            "High temperature for creativity",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "Schemas, few-shot JSON, low temperature, and validation with retry all support determinism. High temperature adds randomness."
    },
    {
        "id": 9,
        "day": "Day 2: Prompt Engineering",
        "question": "What is the primary purpose of role/persona prompting?",
        "options": [
            "Narrows vocabulary and reasoning style to domain expertise",
            "Reduces the model's size",
            "Changes the tokenization algorithm",
            "Replaces retrieval completely",
        ],
        "correct": [0],
        "multi": False,
        "explanation": "Role/persona prompting narrows the model's language and reasoning style to fit a domain."
    },
    {
        "id": 10,
        "day": "Day 2: Prompt Engineering",
        "question": "Which steps are part of iterative prompt refinement? (select all that apply)",
        "options": [
            "Define target schema and baseline prompt",
            "Test on messy samples to observe failures",
            "Add targeted constraints and few-shot for edge cases",
            "Automate validation tests",
            "Accept the first output without testing",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "Refinement is iterative: define, test, refine on failures, and automate checks. Accepting the first output ignores failure modes."
    },
    # ------------------------- DAY 3 -------------------------
    {
        "id": 11,
        "day": "Day 3: RAG Fundamentals",
        "question": "What does Retrieval-Augmented Generation (RAG) combine?",
        "options": [
            "Fine-tuning and prompt engineering",
            "A retrieval system with an LLM generator, grounding answers in external documents without retraining",
            "Only web scraping without any LLM",
            "Traditional ML classifiers only",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "RAG combines retrieval with an LLM generator, grounding answers in external documents without retraining."
    },
    {
        "id": 12,
        "day": "Day 3: RAG Fundamentals",
        "question": "Which steps are part of the RAG ingestion and indexing pipeline? (select all that apply)",
        "options": [
            "Document loading (PDFs, DBs, web)",
            "Text chunking with size and overlap",
            "Dense vector embedding generation",
            "Storing embeddings & metadata in a vector database",
            "Deleting source documents immediately",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "Load → chunk → embed → store in vector DB. Deleting sources is not part of ingestion."
    },
    {
        "id": 13,
        "day": "Day 3: RAG Fundamentals",
        "question": "How do chunk size and overlap affect retrieval quality in RAG?",
        "options": [
            "Larger chunks always improve accuracy",
            "Small chunks improve precision but may lose context; large chunks preserve context but add noise; overlap prevents cutting sentences",
            "Chunk size does not affect retrieval",
            "Only fixed-size chunking works",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Small chunks = higher precision but less context; large = more context but noise. Overlap preserves boundary sentences."
    },
    {
        "id": 14,
        "day": "Day 3: RAG Fundamentals",
        "question": "What are dense vector embeddings?",
        "options": [
            "Random numeric arrays with no semantic meaning",
            "High-dimensional vectors capturing semantic meaning; similarity computed via cosine/L2 with ANN search (e.g., HNSW)",
            "Sparse keyword indices",
            "Only used for images",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Dense embeddings capture semantic meaning; similarity is computed with cosine/L2 and can use ANN structures like HNSW."
    },
    {
        "id": 15,
        "day": "Day 3: RAG Fundamentals",
        "question": "Which instruction should be in a source-grounded RAG prompt?",
        "options": [
            "\"Be creative and ignore context\"",
            "\"Answer using ONLY the provided context; if the answer is missing say 'I don't know'\"",
            "\"Use your internal knowledge first\"",
            "\"Never cite sources\"",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Grounded prompts restrict answers to provided context and instruct the model to admit when evidence is missing."
    },
    # ------------------------- DAY 4 -------------------------
    {
        "id": 16,
        "day": "Day 4: Advanced RAG & Retrieval Optimization",
        "question": "Which are limitations of baseline dense semantic retrieval? (select all that apply)",
        "options": [
            "Can miss exact keywords, product codes, acronyms",
            "Struggles with rare terms and specific terminology",
            "Always finds exact matches with 100% accuracy",
            "Can retrieve semantically similar but factually wrong chunks",
        ],
        "correct": [0, 1, 3],
        "multi": True,
        "explanation": "Dense retrieval can miss exact/rare terms and return semantically similar but wrong chunks. It is not always 100% accurate."
    },
    {
        "id": 17,
        "day": "Day 4: Advanced RAG & Retrieval Optimization",
        "question": "Which are query optimization strategies in Advanced RAG? (select all that apply)",
        "options": [
            "Query rewriting (formalizing vague terms)",
            "Query expansion (synonyms/acronyms)",
            "Multi-query decomposition",
            "Deleting the query",
        ],
        "correct": [0, 1, 2],
        "multi": True,
        "explanation": "Rewriting, expansion, and decomposition all improve retrieval; deleting the query is not a strategy."
    },
    {
        "id": 18,
        "day": "Day 4: Advanced RAG & Retrieval Optimization",
        "question": "What is the purpose of metadata pre-filtering in a RAG vector store?",
        "options": [
            "Randomly remove chunks",
            "Restrict the candidate search space by metadata conditions (e.g., ticker, year) before/with similarity search, reducing noise",
            "Replace the embedding step entirely",
            "Encrypt vectors",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Metadata pre-filtering restricts candidates by tags like ticker/year, reducing noise and enforcing scope."
    },
    {
        "id": 19,
        "day": "Day 4: Advanced RAG & Retrieval Optimization",
        "question": "How does cross-encoder reranking differ from bi-encoder retrieval?",
        "options": [
            "Cross-encoder is faster than bi-encoder",
            "Bi-encoder fetches broad candidates (e.g., Top-50) fast; cross-encoder jointly scores query+chunk for precision at the cost of latency",
            "They are identical algorithms",
            "Cross-encoder is only for images",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Two-stage: fast bi-encoder recall + precise cross-encoder scoring. Cross-encoder trades latency for precision."
    },
    {
        "id": 20,
        "day": "Day 4: Advanced RAG & Retrieval Optimization",
        "question": "What is multi-query decomposition and when is it useful?",
        "options": [
            "Combines all queries into one",
            "Breaks complex multi-part questions into focused sub-queries and combines results",
            "Ignores the original question",
            "Only works for single-word queries",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Multi-query decomposition splits complex questions into focused sub-queries and combines evidence."
    },
    # ------------------------- DAY 5 -------------------------
    {
        "id": 21,
        "day": "Day 5: Agentic RAG & Quality Evaluation",
        "question": "What distinguishes Agentic RAG from simple RAG?",
        "options": [
            "Same thing with a new name",
            "Uses an LLM agent to plan, select tools (SQL, vector, API), observe and iterate — rather than a single static vector lookup",
            "Only uses keyword search",
            "Only works offline",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Agentic RAG plans, selects tools, observes, and iterates — instead of a single static vector retrieval."
    },
    {
        "id": 22,
        "day": "Day 5: Agentic RAG & Quality Evaluation",
        "question": "What do strict max-step limits in an agentic loop prevent? (select all that apply)",
        "options": [
            "Infinite loops",
            "Runaway API costs",
            "Excessive latency",
            "Better answer quality",
        ],
        "correct": [0, 1, 2],
        "multi": True,
        "explanation": "Max-step limits prevent infinite loops, runaway cost, and excessive latency. They don't cause better quality."
    },
    {
        "id": 23,
        "day": "Day 5: Agentic RAG & Quality Evaluation",
        "question": "Which are valid grounding/faithfulness evaluation checks? (select all that apply)",
        "options": [
            "Retrieval relevance (do chunks address the question?)",
            "Faithfulness (every claim supported by context/tools)",
            "Hallucination detection (unsupported numbers/claims)",
            "Answer completeness (all sub-parts covered)",
            "Model size reduction",
        ],
        "correct": [0, 1, 2, 3],
        "multi": True,
        "explanation": "Relevance, faithfulness, hallucination detection, and completeness are all valid checks. Model size reduction is unrelated."
    },
    {
        "id": 24,
        "day": "Day 5: Agentic RAG & Quality Evaluation",
        "question": "How do inline source citations help in grounded RAG answers?",
        "options": [
            "Making answers longer without purpose",
            "Providing auditability and verifiable grounding for each claim",
            "Preventing model updates",
            "Replacing the need for tools",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Inline citations make each claim auditable and verifiable against source evidence."
    },
    {
        "id": 25,
        "day": "Day 5: Agentic RAG & Quality Evaluation",
        "question": "What is the typical order of an Agentic RAG workflow?",
        "options": [
            "Answer → Tools → Plan",
            "Receive task → Plan → Route to tools (SQL/vector/calculator) → Evaluate sufficiency → Synthesize grounded answer → Grounding checks",
            "Only retrieve chunks then answer",
            "Only call calculator",
        ],
        "correct": [1],
        "multi": False,
        "explanation": "Plan → tool execution → sufficiency check → grounded synthesis → grounding verification."
    },
]

MAX_SCORE_PER_Q = 5
TOTAL_MAX_SCORE = len(QUESTIONS) * MAX_SCORE_PER_Q

# =============================================================================
# DATABASE LAYER
# =============================================================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            name TEXT,
            place TEXT,
            email TEXT,
            mobile TEXT,
            qualification TEXT,
            started_at TEXT,
            submitted_at TEXT,
            total_score REAL,
            max_score INTEGER,
            percentage REAL
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS responses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            question_id INTEGER,
            day TEXT,
            selected_indices TEXT,
            correct_indices TEXT,
            is_correct INTEGER,
            score REAL,
            answered_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def generate_session_id():
    return "STU-" + uuid.uuid4().hex[:8].upper()


def save_session_info(sid, info):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT OR IGNORE INTO sessions
        (session_id, name, place, email, mobile, qualification, started_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        sid, info["name"], info["place"], info["email"],
        info["mobile"], info["qualification"], datetime.now().isoformat()
    ))
    c.execute("""
        UPDATE sessions SET name=?, place=?, email=?, mobile=?, qualification=?
        WHERE session_id=?
    """, (info["name"], info["place"], info["email"], info["mobile"], info["qualification"], sid))
    conn.commit()
    conn.close()


def save_response(sid, q_id, day, selected, correct, is_correct, score):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM responses WHERE session_id=? AND question_id=?", (sid, q_id))
    c.execute("""
        INSERT INTO responses
        (session_id, question_id, day, selected_indices, correct_indices, is_correct, score, answered_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        sid, q_id, day, json.dumps(selected), json.dumps(correct),
        int(is_correct), score, datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


def finalize_session(sid):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT SUM(score), COUNT(*) FROM responses WHERE session_id=?", (sid,))
    total, count = c.fetchone()
    total = total or 0
    pct = (total / TOTAL_MAX_SCORE * 100) if TOTAL_MAX_SCORE else 0
    c.execute("""
        UPDATE sessions SET submitted_at=?, total_score=?, max_score=?, percentage=?
        WHERE session_id=?
    """, (datetime.now().isoformat(), total, TOTAL_MAX_SCORE, pct, sid))
    conn.commit()
    conn.close()


def get_session(sid):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM sessions WHERE session_id=?", conn, params=(sid,))
    conn.close()
    return df.iloc[0].to_dict() if not df.empty else None


def get_responses(sid):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM responses WHERE session_id=? ORDER BY question_id",
        conn, params=(sid,)
    )
    conn.close()
    return df


# =============================================================================
# GRADING
# =============================================================================
def grade_mcq(selected_set, correct_set):
    """Returns 0-5 partial credit score."""
    if not correct_set:
        return 0.0
    if selected_set == correct_set:
        return 5.0
    hits = len(selected_set & correct_set)
    wrong = len(selected_set - correct_set)
    raw = (hits - wrong * 0.5) / len(correct_set)
    return float(max(0, min(4, round(5 * raw))))


# =============================================================================
# STREAMLIT SETUP
# =============================================================================
st.set_page_config(page_title="GenAI & RAG 5-Day Assessment", page_icon="🎓", layout="wide")

init_db()

if "session_id" not in st.session_state:
    st.session_state.session_id = generate_session_id()

# =============================================================================
# SIDEBAR — Session management
# =============================================================================
with st.sidebar:
    st.title("🎓 5-Day Assessment")
    st.caption("GenAI · Agentic AI · RAG")
    st.divider()

    st.subheader("🔑 Your Session ID")
    st.code(st.session_state.session_id, language=None)
    st.caption("Save this ID to resume later on another device.")

    with st.expander("🔄 Resume a Session"):
        resume_input = st.text_input("Enter existing Session ID:", key="resume_input")
        if st.button("Resume", key="resume_btn"):
            if resume_input.strip():
                st.session_state.session_id = resume_input.strip().upper()
                st.session_state.pop("current_idx", None)
                st.rerun()

    if st.button("🆕 Start Fresh Session"):
        st.session_state.session_id = generate_session_id()
        st.session_state.pop("current_idx", None)
        st.rerun()

    st.divider()

    sid = st.session_state.session_id
    session = get_session(sid)
    resp = get_responses(sid)

    if session and session.get("name"):
        st.success(f"👤 {session['name']}")
        st.caption(f"📧 {session.get('email', '')}")

    st.metric("Progress", f"{len(resp)}/{len(QUESTIONS)}")
    if len(resp) > 0:
        st.progress(min(1.0, len(resp) / len(QUESTIONS)))

    if session and session.get("submitted_at"):
        st.info(f"✅ Submitted — {session['percentage']:.1f}%")

# =============================================================================
# MAIN TABS
# =============================================================================
tab_quiz, tab_dash = st.tabs(["📝 Take Assessment", "📊 Class Dashboard"])


# =============================================================================
# QUIZ TAB
# =============================================================================
def show_info_form(sid):
    st.subheader("📋 Personal Information")
    st.caption("Your details are stored with your Session ID in the local SQLite database.")

    with st.form("personal_info_form"):
        col1, col2 = st.columns(2)
        name = col1.text_input("Full Name*")
        place = col2.text_input("Place / City*")
        email = col1.text_input("Email*")
        mobile = col2.text_input("Mobile Number*")
        qualification = st.text_input("Highest Qualification*")
        submitted = st.form_submit_button("Start Assessment", type="primary")

        if submitted:
            errors = []
            if not name.strip() or len(name.strip()) < 2 or not name.replace(" ", "").isalpha():
                errors.append("Please enter a valid name (alphabetic, min 2 letters).")
            if not place.strip() or len(place.strip()) < 2:
                errors.append("Please enter a valid place.")
            if not email.strip() or "@" not in email:
                errors.append("Please enter a valid email.")
            if not mobile.strip() or len(mobile.strip()) < 6:
                errors.append("Please enter a valid mobile number.")
            if not qualification.strip():
                errors.append("Please enter your highest qualification.")

            if errors:
                for e in errors:
                    st.error(e)
            else:
                save_session_info(sid, {
                    "name": name.strip(),
                    "place": place.strip(),
                    "email": email.strip(),
                    "mobile": mobile.strip(),
                    "qualification": qualification.strip(),
                })
                st.rerun()


def show_results(sid):
    session = get_session(sid)
    resp = get_responses(sid)

    st.success(f"🎉 Assessment Complete — {session['name']}!")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Score", f"{session['total_score']:.0f}/{session['max_score']}")
    col2.metric("Percentage", f"{session['percentage']:.1f}%")
    col3.metric("Avg / Question", f"{session['total_score'] / len(QUESTIONS):.2f}/5")
    correct_count = int(resp["is_correct"].sum()) if not resp.empty else 0
    col4.metric("Fully Correct", f"{correct_count}/{len(QUESTIONS)}")

    st.subheader("📅 Score by Day")
    if not resp.empty:
        day_stats = resp.groupby("day")["score"].agg(["sum", "mean", "count"]).reset_index()
        day_stats["max"] = day_stats["count"] * MAX_SCORE_PER_Q
        day_stats["percentage"] = (day_stats["sum"] / day_stats["max"] * 100).round(1)
        day_stats = day_stats.rename(columns={
            "day": "Day", "sum": "Total Score", "mean": "Avg Score",
            "count": "Questions", "max": "Max", "percentage": "Percentage"
        })
        st.dataframe(day_stats, width="stretch", hide_index=True)

    st.subheader("📝 Review All Answers")
    for q in QUESTIONS:
        row = resp[resp["question_id"] == q["id"]] if not resp.empty else pd.DataFrame()
        header = f"Q{q['id']} — {q['day']} — {q['question'][:70]}..."
        with st.expander(header):
            if row.empty:
                st.warning("Not answered.")
                continue
            r = row.iloc[0]
            sel = json.loads(r["selected_indices"])
            cor = json.loads(r["correct_indices"])
            st.metric("Score", f"{r['score']:.0f}/5")
            for i, opt in enumerate(q["options"]):
                letter = chr(65 + i)
                if i in sel and i in cor:
                    st.success(f"✅ {letter}. {opt}")
                elif i in cor:
                    st.info(f"✔️ {letter}. {opt}  (correct answer)")
                elif i in sel:
                    st.error(f"❌ {letter}. {opt}  (your selection)")
                else:
                    st.text(f"   {letter}. {opt}")
            if q.get("explanation"):
                st.caption(f"💡 {q['explanation']}")


def show_quiz(sid):
    resp = get_responses(sid)
    answered_map = {r["question_id"]: r for _, r in resp.iterrows()} if not resp.empty else {}

    if "current_idx" not in st.session_state:
        st.session_state.current_idx = 0
        for i, q in enumerate(QUESTIONS):
            if q["id"] not in answered_map:
                st.session_state.current_idx = i
                break
        else:
            st.session_state.current_idx = len(QUESTIONS)

    idx = st.session_state.current_idx

    if idx >= len(QUESTIONS):
        session = get_session(sid)
        if not session.get("submitted_at"):
            finalize_session(sid)
        show_results(sid)
        return

    q = QUESTIONS[idx]
    answered = q["id"] in answered_map

    st.progress(min(1.0, idx / len(QUESTIONS)))
    st.caption(f"**Question {idx + 1} of {len(QUESTIONS)}** · 📅 {q['day']}")

    st.markdown(f"### {q['question']}")
    st.caption("🔘 Select ONE correct option" if not q["multi"] else "☑️ Select ALL that apply (multiple answers possible)")

    if answered:
        row = answered_map[q["id"]]
        sel = json.loads(row["selected_indices"])
        cor = json.loads(row["correct_indices"])
        score = row["score"]

        for i, opt in enumerate(q["options"]):
            letter = chr(65 + i)
            if i in sel and i in cor:
                st.success(f"✅ {letter}. {opt}")
            elif i in cor:
                st.info(f"✔️ {letter}. {opt}  (correct answer)")
            elif i in sel:
                st.error(f"❌ {letter}. {opt}  (your selection)")
            else:
                st.text(f"   {letter}. {opt}")

        st.metric("Score for this question", f"{score:.0f}/5")
        if q.get("explanation"):
            st.info(f"💡 {q['explanation']}")

        btn_label = "Next Question →" if idx < len(QUESTIONS) - 1 else "Finish & See Results →"
        if st.button(btn_label, type="primary", key=f"next_{q['id']}"):
            st.session_state.current_idx = idx + 1
            st.rerun()
    else:
        if q["multi"]:
            selected = st.multiselect(
                "Your answer:",
                options=list(range(len(q["options"]))),
                format_func=lambda i: f"{chr(65 + i)}. {q['options'][i]}",
                key=f"sel_{q['id']}",
            )
        else:
            selected = st.radio(
                "Your answer:",
                options=list(range(len(q["options"]))),
                format_func=lambda i: f"{chr(65 + i)}. {q['options'][i]}",
                key=f"rad_{q['id']}",
            )

        if st.button("Submit Answer", type="primary", key=f"sub_{q['id']}"):
            correct = set(q["correct"])
            if isinstance(selected, list):
                sel_set = set(selected)
            elif selected is not None:
                sel_set = {selected}
            else:
                sel_set = set()

            if not sel_set:
                st.warning("Please select at least one option before submitting.")
            else:
                score = grade_mcq(sel_set, correct)
                is_correct = sel_set == correct
                save_response(
                    sid, q["id"], q["day"], list(sel_set), list(correct),
                    is_correct, score
                )
                st.rerun()


with tab_quiz:
    sid = st.session_state.session_id
    session = get_session(sid)

    if session and session.get("submitted_at"):
        st.info("✅ You have already submitted this assessment. Switch to the dashboard tab for aggregated class results.")
        show_results(sid)
    elif session and session.get("name"):
        show_quiz(sid)
    else:
        show_info_form(sid)


# =============================================================================
# DASHBOARD TAB
# =============================================================================
def show_dashboard():
    conn = sqlite3.connect(DB_PATH)
    sessions = pd.read_sql_query(
        "SELECT * FROM sessions WHERE submitted_at IS NOT NULL", conn
    )
    responses = pd.read_sql_query("SELECT * FROM responses", conn)
    conn.close()

    if sessions.empty:
        st.info("📭 No completed submissions yet. Complete the assessment to see aggregated results.")
        return

    st.markdown(f"### 📊 Class Dashboard — {len(sessions)} completed submission(s)")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Students", len(sessions))
    col2.metric("Avg Score", f"{sessions['percentage'].mean():.1f}%")
    col3.metric("Median Score", f"{sessions['percentage'].median():.1f}%")
    pass_rate = (sessions["percentage"] >= 60).sum() / len(sessions) * 100
    col4.metric("Pass Rate (≥60%)", f"{pass_rate:.0f}%")

    st.subheader("📈 Score Distribution")
    bins = [0, 20, 40, 60, 80, 100]
    labels = ["0-20", "21-40", "41-60", "61-80", "81-100"]
    hist = pd.cut(sessions["percentage"], bins=bins, labels=labels, include_lowest=True)
    dist = hist.value_counts().sort_index()
    st.bar_chart(dist)

    st.subheader("📅 Average Score by Day")
    if not responses.empty:
        day_avg = responses.groupby("day")["score"].mean().round(2)
        st.bar_chart(day_avg)

    st.subheader("🎯 Question Difficulty (avg score out of 5 — lowest first)")
    if not responses.empty:
        q_avg = responses.groupby("question_id")["score"].mean().round(2).reset_index()
        q_map = {q["id"]: q["question"][:70] + "..." for q in QUESTIONS}
        q_avg["question_text"] = q_avg["question_id"].map(q_map)
        q_avg = q_avg.sort_values("score").rename(columns={
            "question_id": "Q#", "score": "Avg Score", "question_text": "Question"
        })
        st.dataframe(q_avg, width="stretch", hide_index=True)

    st.subheader("🏆 Leaderboard (Top 10)")
    lb = sessions[["name", "place", "total_score", "max_score", "percentage", "submitted_at"]].copy()
    lb = lb.sort_values("percentage", ascending=False).head(10).reset_index(drop=True)
    lb.index = lb.index + 1
    lb = lb.rename(columns={
        "name": "Name", "place": "Place", "total_score": "Score",
        "max_score": "Max", "percentage": "Percentage (%)", "submitted_at": "Submitted At"
    })
    st.dataframe(lb, width="stretch")

    st.subheader("🕒 Recent Submissions")
    recent = sessions[["name", "email", "qualification", "percentage", "submitted_at"]].copy()
    recent = recent.sort_values("submitted_at", ascending=False).head(10).reset_index(drop=True)
    recent = recent.rename(columns={
        "name": "Name", "email": "Email", "qualification": "Qualification",
        "percentage": "Percentage (%)", "submitted_at": "Submitted At"
    })
    st.dataframe(recent, width="stretch", hide_index=True)


with tab_dash:
    show_dashboard()
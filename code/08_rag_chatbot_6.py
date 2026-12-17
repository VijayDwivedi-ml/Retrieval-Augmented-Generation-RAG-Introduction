import os
import io
import re
import json
import time
import sqlite3
import requests
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

# Optional DOCX support
try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import docx2txt
    DOCX2TXT_AVAILABLE = True
except ImportError:
    DOCX2TXT_AVAILABLE = False

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & ARCHITECTURE 05 STYLING
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Agentic RAG — Plan, Select Tools & Iterate",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

st.markdown("""
<style>
    .arch-badge {
        color: #0d9488;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .arch-title {
        font-size: 2rem;
        font-weight: 800;
        margin-top: 0px;
        margin-bottom: 1rem;
        color: #0f172a;
    }
    .pipe-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 600;
        font-size: 0.88rem;
        color: #0f172a;
    }
    .pipe-box-blue {
        background-color: #eff6ff;
        border: 2px solid #93c5fd;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: #1d4ed8;
    }
    .pipe-box-green {
        background-color: #ecfdf5;
        border: 2px solid #6ee7b7;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: #047857;
    }
    .pipe-box-loop {
        background-color: #f8fafc;
        border: 2px dashed #94a3b8;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: #334155;
    }
    .pipe-box-teal {
        background-color: #0f766e;
        border: 2px solid #0d9488;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: white;
        box-shadow: 0 4px 6px -1px rgba(15, 118, 110, 0.35);
    }
    .pipe-arrow {
        text-align: center;
        font-size: 1.4rem;
        color: #0d9488;
        font-weight: bold;
        padding-top: 8px;
    }
    .info-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        height: 100%;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .info-card-title-blue { color: #2563eb; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-title-green { color: #0d9488; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-title-red { color: #dc2626; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-text { color: #334155; font-size: 0.92rem; line-height: 1.45; }
    .step-card {
        border: 1px solid #cbd5e1;
        border-left: 5px solid #0d9488;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 10px;
        background-color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


embedding_model = load_embedding_model()
client = get_groq_client()

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db_path" not in st.session_state:
    st.session_state.db_path = "agentic_suppliers.db"
if "docs_chunks" not in st.session_state:
    st.session_state.docs_chunks = []
if "docs_index" not in st.session_state:
    st.session_state.docs_index = None
if "docs_sources" not in st.session_state:
    st.session_state.docs_sources = []
if "last_agent_trace" not in st.session_state:
    st.session_state.last_agent_trace = None

# -----------------------------------------------------------------------------
# 2. ARCHITECTURE HEADER & EDUCATIONAL CARDS (IMAGE 05 OF 07)
# -----------------------------------------------------------------------------
st.markdown('<div class="arch-badge">ARCHITECTURE 05 OF 07</div>', unsafe_allow_html=True)
st.markdown('<div class="arch-title">5. Agentic RAG — Plan, Select Tools &amp; Iterate</div>', unsafe_allow_html=True)

pipeline_steps = [
    ("Complex Task", "pipe-box"),
    ("Agent Plans", "pipe-box-blue"),
    ("Docs / SQL / Web", "pipe-box-green"),
    ("Sufficient? Loop", "pipe-box-loop"),
    ("Final Synthesis", "pipe-box-teal"),
]

cols = st.columns([3.1, 0.8, 3.1, 0.8, 3.1, 0.8, 3.1, 0.8, 3.1])
for i, (label, css_class) in enumerate(pipeline_steps):
    col_idx = i * 2
    cols[col_idx].markdown(f'<div class="{css_class}">{label}</div>', unsafe_allow_html=True)
    if i < len(pipeline_steps) - 1:
        cols[col_idx + 1].markdown('<div class="pipe-arrow">→</div>', unsafe_allow_html=True)

st.write("")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-blue">💡 Why Use It</div>
        <div class="info-card-text">
            Handles multi-part research requiring SQL, APIs, and multiple doc searches.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-green">📝 Simple Example</div>
        <div class="info-card-text">
            <i>"Compare two suppliers' delays and find root cause"</i> → Queries DB + PDFs.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-red">⚠️ Watch-Out</div>
        <div class="info-card-text">
            Loops increase cost and latency; enforce strict max-step limits.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# -----------------------------------------------------------------------------
# 3. DATA & STORAGE SETUP HELPERS (SQLITE + PDF/DOCX + VECTOR STORE)
# -----------------------------------------------------------------------------
def init_sqlite_demo_db(db_path):
    """Initializes local SQLite storage with realistic supplier delay & root-cause data."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS supplier_delays")
    cur.execute("""
        CREATE TABLE supplier_delays (
            supplier_id INTEGER PRIMARY KEY,
            supplier_name TEXT,
            region TEXT,
            avg_delay_days REAL,
            on_time_rate_pct REAL,
            primary_issue TEXT,
            quarter TEXT
        )
    """)
    rows = [
        (1, "Alpha Logistics", "APAC", 4.8, 82.5, "Port customs backlog & chip shortage", "Q3-2025"),
        (2, "Beta Freight", "EMEA", 6.2, 74.0, "Warehouse strike & ERP sync failure", "Q3-2025"),
        (3, "Gamma Supply", "NA", 2.1, 94.0, "Minor weather rerouting", "Q3-2025"),
        (4, "Alpha Logistics", "EMEA", 5.1, 80.0, "Customs documentation mismatch", "Q4-2025"),
    ]
    cur.executemany("INSERT INTO supplier_delays VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def load_csv_to_sqlite(df, db_path):
    conn = sqlite3.connect(db_path)
    df.to_sql("supplier_delays", conn, if_exists="replace", index=False)
    conn.close()


def extract_file_text(file_obj, filename):
    """Supports PDF, DOCX, TXT, and MD."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(file_obj)
        text = ""
        for page_num, page in enumerate(reader.pages, start=1):
            pt = page.extract_text()
            if pt:
                text += f"[Page {page_num}]\n{pt}\n"
        return text
    elif lower.endswith(".docx"):
        if DOCX_AVAILABLE:
            doc = docx.Document(file_obj)
            return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        elif DOCX2TXT_AVAILABLE:
            return docx2txt.process(file_obj)
        else:
            raise ImportError("Install `python-docx` or `docx2txt` to read .docx files.")
    else:
        return file_obj.read().decode("utf-8", errors="ignore")


def split_chunks(text, chunk_size=600, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        c = text[start:start + chunk_size]
        if c.strip():
            chunks.append(c)
        start += chunk_size - overlap
    return chunks


def build_vector_store(documents_dict, chunk_size=600, overlap=100):
    """
    documents_dict: {source_name: raw_text}
    Returns: chunks, sources, faiss_index
    """
    all_chunks = []
    all_sources = []
    for src, raw_text in documents_dict.items():
        parts = split_chunks(raw_text, chunk_size, overlap)
        for p in parts:
            all_chunks.append(p)
            all_sources.append(src)

    if not all_chunks:
        return [], [], None

    embeddings = np.asarray(embedding_model.encode(all_chunks), dtype="float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return all_chunks, all_sources, index


def get_demo_documents():
    """Built-in Supplier Alpha & Beta incident PDF/text reports for instant testing."""
    return {
        "Supplier_Alpha_Incident_Report.pdf": """SUPPLIER ALPHA LOGISTICS — Q3 DELAY ROOT CAUSE REPORT
Region: APAC
Average Delay: 4.8 days (On-time rate: 82.5%)
Root Cause Analysis:
In July 2025, Supplier Alpha experienced a severe customs backlog at the Shanghai and Singapore ports due to new export inspection rules. Simultaneously, a critical microcontroller chip shortage delayed assembly by 9 days.
Mitigation Plan: Alpha shifted 30% of air freight to direct bonded warehouse transfer starting Q4 2025. Expected delay reduction: 2.5 days.""",

        "Supplier_Beta_Incident_Report.pdf": """SUPPLIER BETA FREIGHT — Q3 DELAY ROOT CAUSE REPORT
Region: EMEA
Average Delay: 6.2 days (On-time rate: 74.0%)
Root Cause Analysis:
Supplier Beta suffered a 6-day warehouse labor strike in Rotterdam during August 2025. Additionally, a failed ERP-to-WMS data sync caused duplicate shipping labels, leaving 1,400 pallets stranded at the hub for 4 days.
Mitigation Plan: Beta deployed an automated API reconciliation bridge on Sept 15 and signed a contingency union agreement for Q4."""
    }


def get_demo_web_api(query):
    """Simulated external logistics API / web lookup so students see tool selection without flaky scraping."""
    mock_web_knowledge = [
        {
            "source": "GlobalLogisticsAPI (Mock External API)",
            "topic": "APAC customs & chip shortage Q3-2025",
            "content": "External API Notice: APAC port inspection backlogs averaged 3.5 days in Q3 2025, while semiconductor lead times improved by 18% in early Q4."
        },
        {
            "source": "TradeWatch Web Feed (Mock Web Search)",
            "topic": "EMEA Rotterdam port & ERP sync outages",
            "content": "External Web Feed: Rotterdam port strike ended late August 2025. Industry analysts note that ERP-WMS sync failures were the #2 cause of EMEA label duplication in Q3."
        }
    ]
    q_lower = query.lower()
    matched = []
    for item in mock_web_knowledge:
        if any(w in q_lower for w in ["api", "web", "external", "port", "chip", "erp", "strike", "alpha", "beta", "delay", "compare"]):
            matched.append(item)
    if not matched:
        matched = mock_web_knowledge
    return matched


# -----------------------------------------------------------------------------
# 4. TOOLS FOR THE AGENT
# -----------------------------------------------------------------------------
def tool_query_sql_db(user_question, db_path):
    """
    Uses LLM to generate a safe SELECT SQL query against `supplier_delays`,
    or uses a reliable fallback query.
    """
    t0 = time.perf_counter()
    sql_query = "SELECT supplier_name, region, avg_delay_days, on_time_rate_pct, primary_issue, quarter FROM supplier_delays ORDER BY avg_delay_days DESC;"

    if client is not None:
        prompt = f"""You are a SQLite expert. Table name: supplier_delays
Columns: supplier_id, supplier_name, region, avg_delay_days, on_time_rate_pct, primary_issue, quarter
Write ONE valid SQLite SELECT query (no markdown, no explanation) to answer:
"{user_question}"
Return ONLY the SQL query."""

        try:
            resp = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=120
            )
            raw_sql = resp.choices[0].message.content.strip()
            raw_sql = re.sub(r"^```sql\s*|```$", "", raw_sql, flags=re.IGNORECASE | re.MULTILINE).strip()
            if raw_sql.upper().startswith("SELECT"):
                sql_query = raw_sql
        except Exception:
            pass

    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(sql_query, conn)
        conn.close()
        latency = time.perf_counter() - t0
        return {
            "tool": "SQL_DB",
            "query": sql_query,
            "dataframe": df,
            "summary": df.to_markdown(index=False),
            "latency": latency
        }
    except Exception as e:
        latency = time.perf_counter() - t0
        return {
            "tool": "SQL_DB",
            "query": sql_query,
            "dataframe": pd.DataFrame(),
            "summary": f"SQL Error: {e}",
            "latency": latency
        }


def tool_search_docs(sub_query, chunks, sources, index, top_k=2):
    """Searches FAISS vector store built from PDF/DOCX/TXT documents."""
    t0 = time.perf_counter()
    if index is None or not chunks:
        return {
            "tool": "DOCS_VECTOR_SEARCH",
            "query": sub_query,
            "results": [],
            "summary": "No documents indexed.",
            "latency": time.perf_counter() - t0
        }

    q_emb = np.asarray(embedding_model.encode([sub_query]), dtype="float32")
    k = min(top_k, len(chunks))
    distances, indices = index.search(q_emb, k=k)

    results = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        results.append({
            "rank": rank,
            "chunk_num": int(idx) + 1,
            "source": sources[idx] if idx < len(sources) else "Document",
            "l2_distance": round(float(dist), 4),
            "text": chunks[idx]
        })

    summary_text = "\n\n".join(
        f"[{r['source']} | L2 Dist: {r['l2_distance']}]\n{r['text']}" for r in results
    )
    latency = time.perf_counter() - t0
    return {
        "tool": "DOCS_VECTOR_SEARCH",
        "query": sub_query,
        "results": results,
        "summary": summary_text,
        "latency": latency
    }


def tool_search_web_api(sub_query):
    """Queries external API / web feed tool."""
    t0 = time.perf_counter()
    items = get_demo_web_api(sub_query)
    summary_text = "\n\n".join(
        f"[{it['source']} | Topic: {it['topic']}]\n{it['content']}" for it in items
    )
    latency = time.perf_counter() - t0
    return {
        "tool": "WEB_API_SEARCH",
        "query": sub_query,
        "results": items,
        "summary": summary_text,
        "latency": latency
    }


# -----------------------------------------------------------------------------
# 5. AGENT PLANNER, SUFFICIENCY EVALUATOR & SYNTHESIZER
# -----------------------------------------------------------------------------
def agent_plan_and_loop(
    user_task,
    db_path,
    docs_chunks,
    docs_sources,
    docs_index,
    max_steps=4,
    docs_top_k=2,
    allowed_tools=None
):
    """
    Executes Plan -> Select Tool -> Observe -> Sufficient? Loop -> Final Synthesis.
    Returns structured trace for visual inspection.
    """
    if allowed_tools is None:
        allowed_tools = ["SQL_DB", "DOCS_VECTOR_SEARCH", "WEB_API_SEARCH"]

    trace_steps = []
    observations = []

    # STEP 1: INITIAL AGENT PLAN
    t_plan_start = time.perf_counter()
    if client is not None:
        plan_prompt = f"""You are an Agentic RAG Planner.
Break the user's complex task into an ordered list of 2-4 tool sub-queries.
Available tools:
- SQL_DB: queries SQLite table `supplier_delays` (columns: supplier_id, supplier_name, region, avg_delay_days, on_time_rate_pct, primary_issue, quarter)
- DOCS_VECTOR_SEARCH: searches incident report PDFs/DOCX (Supplier Alpha and Beta root cause reports)
- WEB_API_SEARCH: searches external logistics/trade API/web feed

User Task: "{user_task}"

Return JSON only with format:
{{"plan": ["sub-query 1 for SQL", "sub-query 2 for DOCS", "sub-query 3 for WEB"], "rationale": "short explanation"}}"""

        try:
            resp = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": plan_prompt}],
                temperature=0.1,
                max_tokens=220
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"^```json\s*|```$", "", raw, flags=re.IGNORECASE | re.MULTILINE).strip()
            parsed = json.loads(raw)
            initial_plan = parsed.get("plan", [])
            rationale = parsed.get("rationale", "LLM generated multi-tool plan.")
        except Exception:
            initial_plan = []
            rationale = "Fallback rule-based multi-tool plan."
    else:
        initial_plan = []
        rationale = "Offline fallback plan (Groq client unavailable)."

    if not initial_plan:
        initial_plan = [
            f"Query supplier_delays SQL table for: {user_task}",
            f"Search Supplier Alpha and Beta incident reports for root causes related to: {user_task}",
            f"Check external logistics API/web feed for {user_task}"
        ]
    plan_latency = time.perf_counter() - t_plan_start

    # Helper to pick next tool from text
    def infer_tool(text, step_idx, used_tools):
        tl = text.lower()
        if ("sql" in tl or "database" in tl or "table" in tl or "average" in tl or "compare" in tl) and "SQL_DB" in allowed_tools and "SQL_DB" not in used_tools:
            return "SQL_DB"
        if ("doc" in tl or "pdf" in tl or "report" in tl or "root cause" in tl or "incident" in tl) and "DOCS_VECTOR_SEARCH" in allowed_tools and "DOCS_VECTOR_SEARCH" not in used_tools:
            return "DOCS_VECTOR_SEARCH"
        if ("web" in tl or "api" in tl or "external" in tl) and "WEB_API_SEARCH" in allowed_tools and "WEB_API_SEARCH" not in used_tools:
            return "WEB_API_SEARCH"
        # Fallback by order
        for candidate in ["SQL_DB", "DOCS_VECTOR_SEARCH", "WEB_API_SEARCH"]:
            if candidate in allowed_tools and candidate not in used_tools:
                return candidate
        return allowed_tools[step_idx % len(allowed_tools)]

    used_tools = []
    stop_reason = "Max-step limit reached (Watch-Out enforced)"
    loop_latencies = []

    # STEP 2 & 3: ITERATIVE LOOP (Max-step bounded!)
    for step_idx in range(max_steps):
        # Determine sub-query for this step
        sub_query = (
            initial_plan[step_idx]
            if step_idx < len(initial_plan)
            else f"Additional details for: {user_task}"
        )
        selected_tool = infer_tool(sub_query, step_idx, used_tools)

        # Execute selected tool
        if selected_tool == "SQL_DB":
            obs = tool_query_sql_db(user_task, db_path)
        elif selected_tool == "DOCS_VECTOR_SEARCH":
            obs = tool_search_docs(sub_query, docs_chunks, docs_sources, docs_index, top_k=docs_top_k)
        else:
            obs = tool_search_web_api(sub_query)

        used_tools.append(selected_tool)
        observations.append(obs)

        # Sufficiency check via LLM (or fallback)
        t_check = time.perf_counter()
        sufficient = False
        sufficiency_reason = ""

        if client is not None:
            obs_digest = "\n".join(
                f"- Step {i+1} [{o['tool']}]: {o['summary'][:450]}" for i, o in enumerate(observations)
            )
            check_prompt = f"""You are an Agentic RAG Sufficiency Evaluator.
User Task: "{user_task}"

Evidence collected so far:
{obs_digest}

Question: Is the collected evidence sufficient to fully answer the user's task?
Reply in JSON only: {{"sufficient": true/false, "reason": "why", "next_subquery": "if false, what else to look up"}}"""

            try:
                chk_resp = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": check_prompt}],
                    temperature=0.0,
                    max_tokens=140
                )
                raw_chk = chk_resp.choices[0].message.content.strip()
                raw_chk = re.sub(r"^```json\s*|```$", "", raw_chk, flags=re.IGNORECASE | re.MULTILINE).strip()
                chk_json = json.loads(raw_chk)
                sufficient = bool(chk_json.get("sufficient", False))
                sufficiency_reason = chk_json.get("reason", "")
                if chk_json.get("next_subquery"):
                    initial_plan.append(chk_json["next_subquery"])
            except Exception:
                # Fallback heuristic: sufficient if at least 2 distinct tools used
                sufficient = len(set(used_tools)) >= 2
                sufficiency_reason = f"Heuristic check: {len(set(used_tools))} distinct tools queried."
        else:
            sufficient = len(set(used_tools)) >= 2
            sufficiency_reason = "Offline heuristic sufficiency check."

        check_latency = time.perf_counter() - t_check
        loop_latencies.append(obs["latency"] + check_latency)

        trace_steps.append({
            "step": step_idx + 1,
            "sub_query": sub_query,
            "tool": selected_tool,
            "observation": obs,
            "sufficient": sufficient,
            "sufficiency_reason": sufficiency_reason,
            "step_latency": obs["latency"] + check_latency
        })

        if sufficient:
            stop_reason = f"Sufficient evidence gathered at Step {step_idx + 1}"
            break

    # STEP 4: FINAL SYNTHESIS
    t_synth = time.perf_counter()
    combined_evidence = "\n\n===\n\n".join(
        f"TOOL: {o['tool']} (Sub-query: {o['query']})\n{o['summary']}"
        for o in observations
    )

    synthesis_prompt = f"""You are an Agentic RAG Synthesizer.
Answer the user's complex task using ONLY the multi-tool evidence below.
Cite which tool(s) provided each fact (SQL_DB, DOCS_VECTOR_SEARCH, or WEB_API_SEARCH).

USER TASK:
{user_task}

MULTI-TOOL EVIDENCE:
{combined_evidence}

FINAL SYNTHESIS:"""

    if client is not None:
        try:
            synth_resp = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": synthesis_prompt}],
                temperature=0.2
            )
            final_answer = synth_resp.choices[0].message.content
        except Exception as e:
            final_answer = f"Error during synthesis: {e}\n\nRaw evidence:\n{combined_evidence}"
    else:
        final_answer = "⚠️ GROQ_API_KEY missing. Raw multi-tool evidence collected:\n\n" + combined_evidence

    synth_latency = time.perf_counter() - t_synth

    total_latency = plan_latency + sum(loop_latencies) + synth_latency

    return {
        "user_task": user_task,
        "rationale": rationale,
        "initial_plan": initial_plan,
        "steps": trace_steps,
        "stop_reason": stop_reason,
        "max_steps": max_steps,
        "final_answer": final_answer,
        "latencies": {
            "Planning": plan_latency,
            "Tool + Sufficiency Loop": sum(loop_latencies),
            "Final Synthesis": synth_latency,
            "Total": total_latency
        }
    }


# -----------------------------------------------------------------------------
# 6. SIDEBAR LAB CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Agentic RAG Controls")

    max_steps = st.slider(
        "🛑 Max Agent Steps (Watch-Out Limit)",
        min_value=1, max_value=6, value=3, step=1,
        help="Strictly limits how many Plan -> Tool -> Check loops the agent can execute to prevent runaway latency/cost."
    )
    docs_top_k = st.slider("Docs Tool Top-K Chunks", min_value=1, max_value=5, value=2, step=1)

    st.markdown("**Allowed Agent Tools:**")
    allow_sql = st.checkbox("🗄️ SQL_DB (SQLite)", value=True)
    allow_docs = st.checkbox("📄 DOCS_VECTOR_SEARCH (PDF/DOCX)", value=True)
    allow_web = st.checkbox("🌐 WEB_API_SEARCH (External API/Web)", value=True)

    allowed_tools = []
    if allow_sql:
        allowed_tools.append("SQL_DB")
    if allow_docs:
        allowed_tools.append("DOCS_VECTOR_SEARCH")
    if allow_web:
        allowed_tools.append("WEB_API_SEARCH")

    if st.button("🗑️ Reset Chat"):
        st.session_state.messages = []
        st.session_state.last_agent_trace = None
        st.rerun()

    if client is None:
        st.error("⚠️ `GROQ_API_KEY` not found in `.env`.")

# -----------------------------------------------------------------------------
# 7. DATA & STORAGE SETUP SECTION (SQLITE + PDF/DOCX + FAISS)
# -----------------------------------------------------------------------------
st.subheader("🗂️ Step 1: Storage & Document Setup (SQLite + PDF/DOCX/DOC + Vector DB)")

with st.expander("📖 Click to View: How PDF, DOCX, & Storage Process Works", expanded=False):
    st.markdown("""
    **Follow this 3-part storage architecture for Agentic RAG:**
    1. **Relational Storage (`SQLite` / CSV)**: Stores structured metrics (supplier delays, rates, regions). The `SQL_DB` tool generates and executes `SELECT` queries against it.
    2. **Unstructured Documents (`PDF` / `DOCX` / `TXT` → `FAISS`)**: Extracts text, splits into overlapping chunks, embeds with `all-MiniLM-L6-v2`, and indexes into FAISS for semantic search (`DOCS_VECTOR_SEARCH`).
    3. **External API / Web Storage (`WEB_API_SEARCH`)**: Queries external feeds/APIs for live context.
    """)

setup_tab1, setup_tab2, setup_tab3 = st.tabs([
    "🗄️ 1. SQL Storage (SQLite / CSV)",
    "📄 2. Document Store (PDF / DOCX / TXT)",
    "🌐 3. Web / API Tool"
])

# --- TAB 1: SQL STORAGE ---
with setup_tab1:
    col_sql1, col_sql2 = st.columns([1, 1])
    with col_sql1:
        if st.button("🔄 Reset & Load Demo SQLite DB", use_container_width=True):
            init_sqlite_demo_db(st.session_state.db_path)
            st.success("✅ SQLite `supplier_delays` table initialized with Demo Data.")
    with col_sql2:
        csv_file = st.file_uploader("Or upload CSV to replace SQLite table:", type=["csv"], key="csv_upload")
        if csv_file is not None:
            df_csv = pd.read_csv(csv_file)
            load_csv_to_sqlite(df_csv, st.session_state.db_path)
            st.success(f"✅ Loaded {len(df_csv)} rows from CSV into SQLite `supplier_delays`.")

    # Ensure DB exists
    if not os.path.exists(st.session_state.db_path):
        init_sqlite_demo_db(st.session_state.db_path)

    try:
        conn = sqlite3.connect(st.session_state.db_path)
        db_df = pd.read_sql_query("SELECT * FROM supplier_delays", conn)
        conn.close()
        st.caption(f"Current SQLite Table `supplier_delays` ({len(db_df)} rows):")
        st.dataframe(db_df, use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Could not read SQLite DB: {e}")

# --- TAB 2: DOCUMENT STORE (PDF / DOCX / TXT) ---
with setup_tab2:
    doc_col1, doc_col2 = st.columns([1, 1])
    with doc_col1:
        if st.button("📄 Load Demo Supplier Incident PDFs (Alpha & Beta)", use_container_width=True):
            demo_docs = get_demo_documents()
            chunks, sources, idx = build_vector_store(demo_docs)
            st.session_state.docs_chunks = chunks
            st.session_state.docs_sources = sources
            st.session_state.docs_index = idx
            st.success(f"✅ Indexed {len(chunks)} chunks from 2 demo Supplier Incident Reports.")
    with doc_col2:
        uploaded_docs = st.file_uploader(
            "Or upload PDF / DOCX / TXT / MD files:",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key="doc_uploads"
        )
        if uploaded_docs:
            docs_dict = {}
            for f in uploaded_docs:
                try:
                    docs_dict[f.name] = extract_file_text(f, f.name)
                except Exception as e:
                    st.error(f"Failed to extract {f.name}: {e}")
            if docs_dict:
                chunks, sources, idx = build_vector_store(docs_dict)
                st.session_state.docs_chunks = chunks
                st.session_state.docs_sources = sources
                st.session_state.docs_index = idx
                st.success(f"✅ Indexed {len(chunks)} chunks from {len(docs_dict)} uploaded file(s).")

    if st.session_state.docs_chunks:
        st.caption(f"Vector DB ready: {len(st.session_state.docs_chunks)} chunks indexed.")
        with st.expander("🧱 View Indexed Document Chunks"):
            df_d = pd.DataFrame({
                "Chunk #": range(1, len(st.session_state.docs_chunks) + 1),
                "Source File": st.session_state.docs_sources,
                "Preview": [c.replace("\n", " ")[:100] + "..." for c in st.session_state.docs_chunks]
            })
            st.dataframe(df_d, use_container_width=True, hide_index=True)
    else:
        st.info("👆 Click 'Load Demo Supplier Incident PDFs' or upload your own PDF/DOCX files.")

# --- TAB 3: WEB / API TOOL ---
with setup_tab3:
    st.info("🌐 **External API / Web Tool Ready**: Provides logistics/trade API notices & web feeds. Works deterministically offline for classroom demos and can be extended with `requests` for live endpoints.")

# Auto-load demo docs & DB on first run so students can test immediately
if not st.session_state.docs_chunks:
    demo_docs = get_demo_documents()
    chunks, sources, idx = build_vector_store(demo_docs)
    st.session_state.docs_chunks = chunks
    st.session_state.docs_sources = sources
    st.session_state.docs_index = idx

st.divider()

# -----------------------------------------------------------------------------
# 8. STEP 2: COMPLEX TASK INPUT & AGENT EXECUTION
# -----------------------------------------------------------------------------
st.subheader("🤖 Step 2: Give the Agent a Complex Multi-Tool Task")

ex1, ex2, ex3 = st.columns(3)
selected_prompt = None
if ex1.button('🎯 "Compare two suppliers\' delays and find root cause"', use_container_width=True):
    selected_prompt = "Compare two suppliers' delays and find root cause"
if ex2.button('🎯 "Compare Alpha & Beta Q3 delays using DB, PDFs & external API"', use_container_width=True):
    selected_prompt = "Compare Alpha and Beta Q3 delays using DB, incident reports, and external API"
if ex3.button('🎯 "Which supplier has the highest delay and what mitigation was planned?"', use_container_width=True):
    selected_prompt = "Which supplier has the highest delay and what mitigation was planned?"

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

typed_task = st.chat_input("Enter a complex multi-part research task...")
user_task = selected_prompt or typed_task

if user_task:
    if not allowed_tools:
        st.warning("Enable at least one tool in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": user_task})
    with st.chat_message("user"):
        st.write(user_task)

    with st.spinner(f"Agent planning & iterating (Max steps: {max_steps})..."):
        trace = agent_plan_and_loop(
            user_task=user_task,
            db_path=st.session_state.db_path,
            docs_chunks=st.session_state.docs_chunks,
            docs_sources=st.session_state.docs_sources,
            docs_index=st.session_state.docs_index,
            max_steps=max_steps,
            docs_top_k=docs_top_k,
            allowed_tools=allowed_tools
        )

    st.session_state.messages.append({"role": "assistant", "content": trace["final_answer"]})
    st.session_state.last_agent_trace = trace

    with st.chat_message("assistant"):
        st.write(trace["final_answer"])

# -----------------------------------------------------------------------------
# 9. "UNDER THE HOOD" VISUAL AGENT TRACE
# -----------------------------------------------------------------------------
if st.session_state.last_agent_trace:
    tr = st.session_state.last_agent_trace
    st.divider()
    st.subheader("🔬 Under the Hood: Agentic Plan → Tool Selection → Sufficiency Loop Trace")

    # 9.1 Plan Card
    with st.container(border=True):
        st.markdown(f"**🧠 1. Agent Plan** — *{tr['rationale']}*")
        for idx, p in enumerate(tr["initial_plan"], start=1):
            st.markdown(f"- **Plan Item {idx}:** {p}")

    # 9.2 Loop Steps Table
    st.markdown(f"**🔄 2. Tool Execution & Sufficiency Loop** (Stop reason: `{tr['stop_reason']}`)")
    loop_summary = pd.DataFrame([
        {
            "Step": s["step"],
            "Sub-Query": s["sub_query"],
            "Tool Selected": s["tool"],
            "Sufficient?": "✅ YES" if s["sufficient"] else "❌ NO (Continue Loop)",
            "Step Latency (s)": round(s["step_latency"], 3),
            "Evaluator Reason": s["sufficiency_reason"]
        }
        for s in tr["steps"]
    ])
    st.dataframe(loop_summary, use_container_width=True, hide_index=True)

    # 9.3 Individual Step Observations
    st.markdown("**🔍 3. Detailed Tool Observations per Step**")
    for s in tr["steps"]:
        obs = s["observation"]
        with st.expander(
            f"Step {s['step']} — Tool: {obs['tool']} | Sufficient: {s['sufficient']} | Latency: {obs['latency']:.2f}s",
            expanded=True
        ):
            st.caption(f"Sub-query: **{obs['query']}**")
            if obs["tool"] == "SQL_DB":
                st.code(obs["query"], language="sql")
                if not obs["dataframe"].empty:
                    st.dataframe(obs["dataframe"], use_container_width=True, hide_index=True)
                else:
                    st.warning(obs["summary"])
            elif obs["tool"] == "DOCS_VECTOR_SEARCH":
                for r in obs.get("results", []):
                    with st.container(border=True):
                        st.markdown(f"**Rank {r['rank']} — `{r['source']}` (Chunk #{r['chunk_num']}, L2 Dist: `{r['l2_distance']}`)**")
                        st.text(r["text"])
            else:
                for it in obs.get("results", []):
                    st.markdown(f"- **{it['source']}** ({it['topic']}): {it['content']}")

    # 9.4 Watch-Out: Latency Breakdown
    st.markdown("**⚠️ 4. Watch-Out Check: Loop Latency & Max-Step Enforcement**")
    lat = tr["latencies"]
    lc1, lc2, lc3, lc4 = st.columns(4)
    lc1.metric("Planning", f"{lat['Planning']:.2f}s")
    lc2.metric("Tool + Sufficiency Loop", f"{lat['Tool + Sufficiency Loop']:.2f}s")
    lc3.metric("Final Synthesis", f"{lat['Final Synthesis']:.2f}s")
    lc4.metric("Total Latency", f"{lat['Total']:.2f}s")

    lat_chart_df = pd.DataFrame({
        "Seconds": [
            round(lat["Planning"], 3),
            round(lat["Tool + Sufficiency Loop"], 3),
            round(lat["Final Synthesis"], 3)
        ]
    }, index=["Planning", "Tool + Sufficiency Loop", "Final Synthesis"])
    st.bar_chart(lat_chart_df, color="#0d9488")
import os
import io
import time
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & SETUP
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Advanced RAG: Query Rewrite & Reranking",
    page_icon="🚀",
    layout="wide"
)

load_dotenv()

# Custom CSS matching the architecture card style
st.markdown("""
<style>
    .arch-badge {
        color: #2563eb;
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
        border: 2px solid #60a5fa;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: #1d4ed8;
    }
    .pipe-box-green-light {
        background-color: #f0fdfa;
        border: 2px solid #5eead4;
        border-radius: 8px;
        padding: 12px 8px;
        text-align: center;
        font-weight: 700;
        font-size: 0.88rem;
        color: #0f766e;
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
        color: #2563eb;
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
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_cross_encoder():
    # Lightweight, fast cross-encoder for student demos
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


@st.cache_resource
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


embedding_model = load_embedding_model()
cross_encoder = load_cross_encoder()
client = get_groq_client()

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_file_id" not in st.session_state:
    st.session_state.indexed_file_id = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "full_text" not in st.session_state:
    st.session_state.full_text = ""
if "last_debug" not in st.session_state:
    st.session_state.last_debug = None

# -----------------------------------------------------------------------------
# 2. ARCHITECTURE HEADER & EDUCATIONAL CARDS (EXACTLY FROM IMAGE 02 OF 07)
# -----------------------------------------------------------------------------
st.markdown('<div class="arch-badge">ARCHITECTURE 02 OF 07</div>', unsafe_allow_html=True)
st.markdown('<div class="arch-title">2. Advanced RAG — Query Rewrite &amp; Reranking</div>', unsafe_allow_html=True)

# Visual 5-step Pipeline matching the image colors
pipeline_steps = [
    ("User Query", "pipe-box"),
    ("Query Rewrite", "pipe-box-blue"),
    ("Retrieve Top-50", "pipe-box"),
    ("Rerank Top-5", "pipe-box-green-light"),
    ("Grounded Answer", "pipe-box-teal"),
]

cols = st.columns([3.2, 0.8, 3.2, 0.8, 3.2, 0.8, 3.2, 0.8, 3.2])
for i, (label, css_class) in enumerate(pipeline_steps):
    col_idx = i * 2
    cols[col_idx].markdown(f'<div class="{css_class}">{label}</div>', unsafe_allow_html=True)
    if i < len(pipeline_steps) - 1:
        cols[col_idx + 1].markdown('<div class="pipe-arrow">→</div>', unsafe_allow_html=True)

st.write("")

# 3 Educational Cards matching the image
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-blue">💡 Why Use It</div>
        <div class="info-card-text">
            Bridges vague user phrasing with formal terminology and filters noise.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-green">📝 Simple Example</div>
        <div class="info-card-text">
            <i>"How do I claim a trip?"</i> → Expands to <i>"travel reimbursement expense policy"</i>.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-red">⚠️ Watch-Out</div>
        <div class="info-card-text">
            Extra LLM rewrite and cross-encoder reranking steps add latency.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# -----------------------------------------------------------------------------
# 3. SIDEBAR LAB CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Advanced RAG Lab Controls")
    st.caption("Compare broad retrieval (Top-50) vs. cross-encoder reranking (Top-5).")

    chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=1500, value=600, step=100)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=300, value=100, step=50)
    retrieve_k = st.slider("Stage 1: Retrieve Top-K (Broad Recall)", min_value=5, max_value=50, value=15, step=5,
                           help="In production, this is often Top-50. Adjustable so small PDFs still have candidates.")
    rerank_n = st.slider("Stage 2: Rerank Top-N (Precision)", min_value=1, max_value=10, value=5, step=1)

    st.divider()
    enable_rewrite = st.toggle("✨ Enable Query Rewrite (LLM)", value=True,
                               help="Expands vague queries into formal search terms.")
    enable_rerank = st.toggle("🎯 Enable Cross-Encoder Reranking", value=True,
                              help="Scores Top-K candidates with a Cross-Encoder and keeps Top-N.")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.last_debug = None
        st.rerun()

    if client is None:
        st.error("⚠️ `GROQ_API_KEY` not found in `.env` file.")

# -----------------------------------------------------------------------------
# 4. HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def extract_text_from_pdf(file_obj):
    reader = PdfReader(file_obj)
    text = ""
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            text += f"[Page {page_num}]\n" + page_text + "\n"
    return text


def create_demo_pdf_bytes():
    """Creates a minimal in-memory text/PDF-like stream with HR Travel Policy content for instant student testing."""
    demo_text = """[Page 1]
Company Employee Travel and Expense Policy (Updated 2025)

1. Purpose and Scope
This policy governs all business travel and travel reimbursement expense claims for full-time and part-time employees. Employees must obtain manager approval prior to booking any business trip or flight.

2. How to Claim a Trip / Reimbursement Procedure
To claim a trip or file a travel reimbursement expense, submit an Expense Report in the Finance Portal within 14 days of returning from travel. Attach itemized receipts for lodging, airfare, ground transportation, and meals.

3. Travel Reimbursement Limits
- Airfare: Economy class for flights under 6 hours; Premium Economy allowed for flights over 6 hours.
- Lodging: Up to $220 per night in standard domestic cities, and $320 per night in high-cost metro areas.
- Meals & Incidentals: Up to $75 per day (Per Diem). Alcohol is not reimbursable.
- Ground Transportation: Standard rideshare or rental car (Compact/Midsize). 

4. Approval and Exceptions
Any trip expense exceeding $1,500 requires VP approval. Corporate credit card purchases must still be reconciled in the travel reimbursement expense system within 7 days.
"""
    return io.BytesIO(demo_text.encode("utf-8"))


def extract_text_from_stream(stream):
    stream.seek(0)
    return stream.read().decode("utf-8", errors="ignore")


def chunk_text(text, chunk_size=600, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def rewrite_query_with_llm(original_query):
    """Expands vague phrasing into formal search terminology."""
    t_start = time.perf_counter()
    if not enable_rewrite or client is None:
        return original_query, 0.0, "Rewrite disabled (using raw query)"

    rewrite_prompt = f"""You are a search query optimizer for an enterprise RAG system.
Rewrite and expand the user's vague question into formal, keyword-rich terminology suitable for vector search against corporate policy documents.
Keep it concise (1-2 sentences). Do NOT answer the question.

Original Question: "{original_query}"

Expanded Search Query:"""

    try:
        resp = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.2,
            max_tokens=80
        )
        rewritten = resp.choices[0].message.content.strip().strip('"')
    except Exception as e:
        rewritten = original_query
        st.warning(f"Rewrite fallback due to error: {e}")

    latency = time.perf_counter() - t_start
    return rewritten, latency, "LLM Query Expansion"


# -----------------------------------------------------------------------------
# 5. STEP 1: DOCUMENT INPUT & VECTOR INDEXING
# -----------------------------------------------------------------------------
st.subheader("📄 Step 1: Load Document & Build Vector Index")
input_mode = st.radio(
    "Choose a document source:",
    ["Load Built-in Demo HR Policy (Try 'How do I claim a trip?')", "Upload your own PDF"],
    horizontal=True
)

source_text = None
source_id = None

if input_mode.startswith("Load Built-in"):
    demo_stream = create_demo_pdf_bytes()
    source_id = f"demo_hr_{chunk_size}_{chunk_overlap}"
    source_text = extract_text_from_stream(demo_stream)
    st.success("✅ Loaded built-in HR Travel Policy document (great for testing vague travel queries).")
else:
    uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
    if uploaded_file:
        source_id = f"{uploaded_file.name}_{uploaded_file.size}_{chunk_size}_{chunk_overlap}"
        source_text = extract_text_from_pdf(uploaded_file)

if source_text:
    if st.session_state.indexed_file_id != source_id:
        with st.spinner("Chunking text and building FAISS Vector DB..."):
            chunks = chunk_text(source_text, chunk_size=chunk_size, overlap=chunk_overlap)
            embeddings = np.asarray(embedding_model.encode(chunks), dtype="float32")
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(embeddings)

            st.session_state.full_text = source_text
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.indexed_file_id = source_id

    chunks = st.session_state.chunks
    index = st.session_state.index

    # Metrics Bar
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Document Length", f"{len(st.session_state.full_text):,} chars")
    m2.metric("Indexed Chunks", f"{len(chunks)}")
    m3.metric("Vector Dim", f"{index.d}")
    m4.metric("Reranker Model", "ms-marco-MiniLM-L-6")

    with st.expander(f"🧱 Inspect Chunked Document ({len(chunks)} chunks)"):
        df_chunks = pd.DataFrame({
            "Chunk #": range(1, len(chunks) + 1),
            "Chars": [len(c) for c in chunks],
            "Preview": [c.replace("\n", " ")[:110] + "..." for c in chunks]
        })
        st.dataframe(df_chunks, use_container_width=True, hide_index=True)

    st.divider()

    # -------------------------------------------------------------------------
    # 6. STEP 2: USER QUERY & ADVANCED RAG PIPELINE
    # -------------------------------------------------------------------------
    st.subheader("💬 Step 2: Ask a Question (Watch Query Rewrite & Reranking in Action)")

    st.caption("Click an example query to test:")
    ex1, ex2, ex3 = st.columns(3)
    selected_example = None
    if ex1.button('🗣️ "How do I claim a trip?" (Vague Query)', use_container_width=True):
        selected_example = "How do I claim a trip?"
    if ex2.button('🗣️ "What are the hotel limits?"', use_container_width=True):
        selected_example = "What are the hotel limits?"
    if ex3.button('🗣️ "Can I expense alcohol?"', use_container_width=True):
        selected_example = "Can I expense alcohol?"

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    typed_query = st.chat_input("Ask a question about the document...")
    user_query = selected_example or typed_query

    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.write(user_query)

        # ---- STEP 2A: QUERY REWRITE ----
        rewritten_query, rewrite_latency, rewrite_note = rewrite_query_with_llm(user_query)
        search_query = rewritten_query if enable_rewrite else user_query

        # ---- STEP 2B: EMBED QUERY & RETRIEVE TOP-K ----
        t_ret_start = time.perf_counter()
        q_embedding = np.asarray(embedding_model.encode([search_query]), dtype="float32")
        k_retrieve = min(retrieve_k, len(chunks))
        distances, indices = index.search(q_embedding, k=k_retrieve)
        retrieve_latency = time.perf_counter() - t_ret_start

        # Build candidate list for Stage 1
        candidates = []
        for faiss_rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
            candidates.append({
                "faiss_rank": faiss_rank,
                "chunk_idx": int(idx),
                "chunk_num": int(idx) + 1,
                "l2_distance": float(dist),
                "text": chunks[idx],
                "cross_encoder_score": None,
                "rerank_rank": None
            })

        # ---- STEP 2C: CROSS-ENCODER RERANK TOP-N ----
        t_rerank_start = time.perf_counter()
        if enable_rerank and len(candidates) > 0:
            pairs = [[search_query, c["text"]] for c in candidates]
            ce_scores = cross_encoder.predict(pairs)
            for c, score in zip(candidates, ce_scores):
                c["cross_encoder_score"] = float(score)

            # Sort by cross-encoder score descending
            candidates_sorted = sorted(candidates, key=lambda x: x["cross_encoder_score"], reverse=True)
            for new_rank, c in enumerate(candidates_sorted, start=1):
                c["rerank_rank"] = new_rank

            final_chunks = candidates_sorted[:min(rerank_n, len(candidates_sorted))]
        else:
            for c in candidates:
                c["cross_encoder_score"] = 0.0
                c["rerank_rank"] = c["faiss_rank"]
            final_chunks = candidates[:min(rerank_n, len(candidates))]

        rerank_latency = time.perf_counter() - t_rerank_start

        # ---- STEP 2D: BUILD PROMPT & GENERATE GROUNDED ANSWER ----
        context = "\n\n---\n\n".join(
            f"[Reranked Chunk #{c['chunk_num']} | CE Score: {c['cross_encoder_score']:.3f}]\n{c['text']}"
            for c in final_chunks
        )

        prompt = f"""Answer the question using ONLY the grounded context below.
If the answer is not present in the context, say: "I don't know based on the document."

ORIGINAL USER QUERY:
{user_query}

REWRITTEN SEARCH QUERY:
{search_query}

GROUNDED CONTEXT (Top-{len(final_chunks)} after Reranking):
{context}
"""
        t_llm_start = time.perf_counter()
        if client is None:
            answer = "⚠️ GROQ_API_KEY missing. Showing retrieved context instead:\n\n" + context
        else:
            with st.spinner("Generating grounded answer..."):
                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{"role": "user", "content": prompt}]
                )
                answer = response.choices[0].message.content
        llm_latency = time.perf_counter() - t_llm_start

        total_latency = rewrite_latency + retrieve_latency + rerank_latency + llm_latency

        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)

        # Save trace for visualization
        st.session_state.last_debug = {
            "user_query": user_query,
            "rewritten_query": rewritten_query,
            "rewrite_note": rewrite_note,
            "candidates": candidates,
            "final_chunks": final_chunks,
            "prompt": prompt,
            "latencies": {
                "Query Rewrite": rewrite_latency,
                "Vector Retrieve": retrieve_latency,
                "Cross-Encoder Rerank": rerank_latency,
                "LLM Generation": llm_latency,
                "Total": total_latency
            }
        }

    # -------------------------------------------------------------------------
    # 7. "UNDER THE HOOD" VISUAL TRACE
    # -------------------------------------------------------------------------
    if st.session_state.last_debug:
        dbg = st.session_state.last_debug
        st.divider()
        st.subheader("🔬 Under the Hood: Advanced RAG Pipeline Trace")

        # 7.1 Query Rewrite Comparison
        st.markdown("#### 1️⃣ Query Rewrite Step")
        rw1, rw2 = st.columns(2)
        with rw1:
            with st.container(border=True):
                st.caption("ORIGINAL USER QUERY (Vague)")
                st.markdown(f"**{dbg['user_query']}**")
        with rw2:
            with st.container(border=True):
                st.caption("REWRITTEN SEARCH QUERY (Formal Terminology)")
                st.markdown(f"**{dbg['rewritten_query']}**")
                st.caption(f"Method: {dbg['rewrite_note']}")

        # 7.2 Retrieve Top-K vs Rerank Top-N Table
        st.markdown(f"#### 2️⃣ Broad Retrieval (Top-{len(dbg['candidates'])}) → Cross-Encoder Reranking (Top-{len(dbg['final_chunks'])})")
        cand_df = pd.DataFrame([
            {
                "FAISS Rank": c["faiss_rank"],
                "Chunk #": c["chunk_num"],
                "L2 Distance": round(c["l2_distance"], 4),
                "Cross-Encoder Score": round(c["cross_encoder_score"], 4) if c["cross_encoder_score"] is not None else None,
                "Rerank Rank": c["rerank_rank"],
                "Kept in Top-N?": "✅ Yes" if c in dbg["final_chunks"] else "❌ Filtered Out",
                "Preview": c["text"].replace("\n", " ")[:85] + "..."
            }
            for c in sorted(dbg["candidates"], key=lambda x: x["rerank_rank"])
        ])
        st.dataframe(cand_df, use_container_width=True, hide_index=True)

        # Visualize Rerank Score Bar Chart
        if enable_rerank:
            chart_df = pd.DataFrame(
                {"Cross-Encoder Score": [c["cross_encoder_score"] for c in sorted(dbg["candidates"], key=lambda x: x["rerank_rank"])]},
                index=[f"Chunk {c['chunk_num']} (Rank {c['rerank_rank']})" for c in sorted(dbg["candidates"], key=lambda x: x["rerank_rank"])]
            )
            st.bar_chart(chart_df, color="#0d9488")

        # Show selected Top-N chunks
        with st.expander(f"📄 View Final Top-{len(dbg['final_chunks'])} Reranked Chunks Sent to LLM", expanded=True):
            for c in sorted(dbg["final_chunks"], key=lambda x: x["rerank_rank"]):
                with st.container(border=True):
                    st.markdown(f"**Rerank #{c['rerank_rank']} (was FAISS #{c['faiss_rank']}) — Chunk {c['chunk_num']}** | CE Score: `{c['cross_encoder_score']:.4f}`")
                    st.text(c["text"])

        # 7.3 Final Prompt
        with st.expander("📝 View Full Prompt Sent to LLM", expanded=False):
            st.code(dbg["prompt"], language=None)

        # 7.4 Latency Breakdown (Directly addresses the Watch-Out!)
        st.markdown("#### 3️⃣ ⚠️ Watch-Out: Latency Breakdown")
        st.caption("Adding LLM Query Rewrite and Cross-Encoder Reranking improves accuracy, but adds measurable latency:")
        lat = dbg["latencies"]
        lat_df = pd.DataFrame({
            "Stage": ["Query Rewrite", "Vector Retrieve", "Cross-Encoder Rerank", "LLM Generation"],
            "Seconds": [
                round(lat["Query Rewrite"], 3),
                round(lat["Vector Retrieve"], 3),
                round(lat["Cross-Encoder Rerank"], 3),
                round(lat["LLM Generation"], 3)
            ]
        }).set_index("Stage")
        st.bar_chart(lat_df, color="#2563eb")
        l1, l2, l3, l4, l5 = st.columns(5)
        l1.metric("Rewrite", f"{lat['Query Rewrite']:.2f}s")
        l2.metric("FAISS Search", f"{lat['Vector Retrieve']:.2f}s")
        l3.metric("Rerank", f"{lat['Cross-Encoder Rerank']:.2f}s")
        l4.metric("LLM Answer", f"{lat['LLM Generation']:.2f}s")
        l5.metric("Total Latency", f"{lat['Total']:.2f}s")

else:
    st.info("👆 Select the built-in HR Policy demo or upload a PDF above to begin.")
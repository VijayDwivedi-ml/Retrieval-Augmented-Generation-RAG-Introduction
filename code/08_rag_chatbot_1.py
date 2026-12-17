import os
import time
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

# -----------------------------------------------------------------------------
# 1. PAGE CONFIG & SETUP
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Naive RAG Explorer",
    page_icon="📚",
    layout="wide"
)

load_dotenv()

# Custom CSS for visual cards & pipeline boxes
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
        background-color: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        font-weight: 600;
        font-size: 0.9rem;
        color: #1e293b;
    }
    .pipe-box-active {
        background-color: #0f766e;
        border: 2px solid #0d9488;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        font-weight: 700;
        font-size: 0.9rem;
        color: white;
        box-shadow: 0 4px 6px -1px rgba(15, 118, 110, 0.3);
    }
    .pipe-arrow {
        text-align: center;
        font-size: 1.5rem;
        color: #2563eb;
        font-weight: bold;
        padding-top: 6px;
    }
    .info-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        height: 100%;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .info-card-title-blue { color: #2563eb; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-title-green { color: #0d9488; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-title-red { color: #dc2626; font-weight: 700; font-size: 1.05rem; margin-bottom: 6px; }
    .info-card-text { color: #334155; font-size: 0.92rem; line-height: 1.4; }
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

# Initialize session state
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
# 2. ARCHITECTURE HEADER & EDUCATIONAL CARDS (FROM IMAGE)
# -----------------------------------------------------------------------------
st.markdown('<div class="arch-badge">ARCHITECTURE 01 OF 07</div>', unsafe_allow_html=True)
st.markdown('<div class="arch-title">1. Naive RAG — Baseline Retrieve-Then-Generate</div>', unsafe_allow_html=True)

# Visual 5-step Pipeline
steps = [
    "User Question",
    "Embed Query",
    "Vector DB Top-K",
    "Prompt + Chunks",
    "LLM Answer"
]
cols = st.columns([3, 1, 3, 1, 3, 1, 3, 1, 3])
for i, step in enumerate(steps):
    col_idx = i * 2
    box_class = "pipe-box-active" if i == 4 else "pipe-box"
    cols[col_idx].markdown(f'<div class="{box_class}">{step}</div>', unsafe_allow_html=True)
    if i < len(steps) - 1:
        cols[col_idx + 1].markdown('<div class="pipe-arrow">→</div>', unsafe_allow_html=True)

st.write("")

# 3 Educational Cards matching the image
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-blue">💡 Why Use It</div>
        <div class="info-card-text">
            Fast baseline giving LLMs access to private knowledge without retraining.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-green">📝 Simple Example</div>
        <div class="info-card-text">
            <i>"What is our travel reimbursement limit?"</i><br>
            → Retrieves HR policy paragraph.
        </div>
    </div>
    """, unsafe_allow_html=True)
with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title-red">⚠️ Watch-Out</div>
        <div class="info-card-text">
            Poor chunking retrieves incomplete evidence; model may still guess.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# -----------------------------------------------------------------------------
# 3. SIDEBAR LAB CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ RAG Lab Controls")
    st.caption("Experiment with parameters to see how Naive RAG behaves.")

    chunk_size = st.slider("Chunk Size (characters)", min_value=200, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap (characters)", min_value=0, max_value=500, value=150, step=50)
    top_k = st.slider("Top-K Retrieved Chunks", min_value=1, max_value=10, value=3, step=1)
    show_debug = st.toggle("🔍 Show 'Under the Hood' Pipeline", value=True)

    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.last_debug = None
        st.rerun()

    if client is None:
        st.error("⚠️ `GROQ_API_KEY` not found in `.env` file.")

# -----------------------------------------------------------------------------
# 4. HELPER FUNCTIONS
# -----------------------------------------------------------------------------
def extract_text(file):
    reader = PdfReader(file)
    text = ""
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            text += f"[Page {page_num}]\n" + page_text + "\n"
    return text


def chunk_text(text, chunk_size=1000, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# -----------------------------------------------------------------------------
# 5. STEP 1 & 2: DOCUMENT UPLOAD, CHUNKING & VECTOR INDEXING
# -----------------------------------------------------------------------------
st.subheader("📄 Step 1: Upload & Index Document")
uploaded_file = st.file_uploader("Upload a PDF document to build the Vector DB", type=["pdf"])

if uploaded_file:
    file_id = f"{uploaded_file.name}_{uploaded_file.size}_{chunk_size}_{chunk_overlap}"
    if st.session_state.indexed_file_id != file_id:
        with st.spinner("Extracting text, chunking, and embedding into Vector DB..."):
            text = extract_text(uploaded_file)
            chunks = chunk_text(text, chunk_size=chunk_size, overlap=chunk_overlap)

            if not chunks:
                st.error("Could not extract text from this PDF.")
                st.stop()

            embeddings = np.asarray(
                embedding_model.encode(chunks),
                dtype="float32"
            )
            index = faiss.IndexFlatL2(embeddings.shape[1])
            index.add(embeddings)

            st.session_state.full_text = text
            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.indexed_file_id = file_id

    chunks = st.session_state.chunks
    index = st.session_state.index
    embeddings_dim = index.d

    # Visual Metrics Bar
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Characters", f"{len(st.session_state.full_text):,}")
    m2.metric("Number of Chunks", f"{len(chunks)}")
    m3.metric("Embedding Dimension", f"{embeddings_dim}")
    m4.metric("Embedding Model", "all-MiniLM-L6-v2")

    # Chunk Inspector
    with st.expander(f"🧱 View Generated Chunks ({len(chunks)} chunks — Chunk Size: {chunk_size}, Overlap: {chunk_overlap})"):
        st.caption("⚠️ Watch-Out: Notice if any chunks cut off sentences or tables mid-way. Adjust sliders in the sidebar to test!")
        chunk_df = pd.DataFrame({
            "Chunk #": range(1, len(chunks) + 1),
            "Length (chars)": [len(c) for c in chunks],
            "Preview": [c.replace("\n", " ")[:120] + "..." for c in chunks]
        })
        st.dataframe(chunk_df, use_container_width=True, hide_index=True)

        selected_chunk_idx = st.selectbox(
            "Inspect full text of a chunk:",
            options=range(len(chunks)),
            format_func=lambda x: f"Chunk {x + 1} ({len(chunks[x])} chars)"
        )
        st.code(chunks[selected_chunk_idx], language=None)

    st.divider()

    # -------------------------------------------------------------------------
    # 6. STEP 3, 4, 5: QUESTION ANSWERING & VISUAL PIPELINE
    # -------------------------------------------------------------------------
    st.subheader("💬 Step 2: Ask a Question")

    # Example prompt buttons (student-friendly)
    st.caption("Try a sample question or type your own below:")
    ex_cols = st.columns(3)
    sample_questions = [
        "What is the main topic of this document?",
        "Summarize the key points.",
        "What is the travel reimbursement limit?"
    ]
    selected_sample = None
    for idx, q_text in enumerate(sample_questions):
        if ex_cols[idx].button(q_text, use_container_width=True):
            selected_sample = q_text

    # Display existing chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat input
    typed_question = st.chat_input("Ask a question about the document...")
    question = selected_sample or typed_question

    if question:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        # --- PIPELINE STEP A: EMBED QUERY ---
        t0 = time.time()
        q_embedding = np.asarray(
            embedding_model.encode([question]),
            dtype="float32"
        )

        # --- PIPELINE STEP B: VECTOR DB TOP-K ---
        k = min(top_k, len(chunks))
        distances, indices = index.search(q_embedding, k=k)

        retrieved_data = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
            # Convert L2 distance to a rough similarity percentage for visual bars
            # Lower L2 distance = closer / better match
            sim_score = max(0.0, 1.0 / (1.0 + float(dist)))
            retrieved_data.append({
                "Rank": rank,
                "Chunk #": int(idx) + 1,
                "L2 Distance (lower=closer)": round(float(dist), 4),
                "Similarity Score": round(sim_score, 3),
                "Text": chunks[idx]
            })

        context = "\n\n---\n\n".join(
            f"[Retrieved Chunk #{item['Chunk #']} | L2 Dist: {item['L2 Distance (lower=closer)']}]\n{item['Text']}"
            for item in retrieved_data
        )

        # --- PIPELINE STEP C: PROMPT + CHUNKS ---
        prompt = f"""Answer the question using ONLY the context below.
If the answer is not present, say: "I don't know based on the document."

CONTEXT:
{context}

QUESTION:
{question}
"""

        # --- PIPELINE STEP D: LLM ANSWER ---
        if client is None:
            st.error("Groq client not initialized. Please check your `.env` file.")
            st.stop()

        with st.spinner("Generating answer from LLM..."):
            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.choices[0].message.content
            elapsed = time.time() - t0

        st.session_state.messages.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.write(answer)

        # Save debug info to session state so it stays visible
        st.session_state.last_debug = {
            "question": question,
            "q_embedding_sample": q_embedding[0][:8].tolist(),
            "q_embedding_shape": q_embedding.shape,
            "retrieved": retrieved_data,
            "prompt": prompt,
            "elapsed": elapsed
        }

    # -------------------------------------------------------------------------
    # 7. "UNDER THE HOOD" VISUALIZATION
    # -------------------------------------------------------------------------
    if show_debug and st.session_state.last_debug:
        dbg = st.session_state.last_debug
        st.divider()
        st.subheader("🔬 Under the Hood: Naive RAG Pipeline Trace")
        st.caption(f"Total query-to-answer time: `{dbg['elapsed']:.2f} seconds`")

        # Step 2 Visual: Embed Query
        with st.expander("🔹 Step 2: Embed Query (Vector Representation)", expanded=True):
            e_col1, e_col2 = st.columns([1, 3])
            e_col1.metric("Vector Shape", str(dbg["q_embedding_shape"]))
            e_col2.write("**First 8 dimensions of the question embedding:**")
            e_col2.code(str([round(x, 4) for x in dbg["q_embedding_sample"]]), language="python")

        # Step 3 Visual: Vector DB Top-K
        with st.expander(f"🔹 Step 3: Vector DB Top-K Retrieval (k={len(dbg['retrieved'])})", expanded=True):
            ret = dbg["retrieved"]
            df_ret = pd.DataFrame([
                {
                    "Rank": r["Rank"],
                    "Chunk #": r["Chunk #"],
                    "L2 Distance (lower=closer)": r["L2 Distance (lower=closer)"],
                    "Similarity Score": r["Similarity Score"],
                    "Preview": r["Text"].replace("\n", " ")[:100] + "..."
                }
                for r in ret
            ])
            st.dataframe(df_ret, use_container_width=True, hide_index=True)

            # Bar chart comparing L2 distances
            chart_df = pd.DataFrame({
                "L2 Distance": [r["L2 Distance (lower=closer)"] for r in ret]
            }, index=[f"Chunk {r['Chunk #']} (Rank {r['Rank']})" for r in ret])
            st.bar_chart(chart_df, color="#2563eb")

            for r in ret:
                with st.container(border=True):
                    st.markdown(f"**Rank {r['Rank']} — Chunk #{r['Chunk #']}** | L2 Distance: `{r['L2 Distance (lower=closer)']}` | Similarity: `{r['Similarity Score']}`")
                    st.progress(min(1.0, r["Similarity Score"]))
                    st.text(r["Text"])

        # Step 4 Visual: Prompt + Chunks
        with st.expander("🔹 Step 4: Final Prompt Sent to LLM", expanded=False):
            st.code(dbg["prompt"], language=None)

        # Step 5 Visual: LLM Answer
        with st.expander("🔹 Step 5: LLM Answer Generation", expanded=False):
            st.info("Model used: `openai/gpt-oss-20b` via Groq API")
            st.write(st.session_state.messages[-1]["content"])

else:
    st.info("👆 Upload a PDF file above to start exploring the Naive RAG pipeline. No PDF? Create a quick sample HR policy PDF and test the example question!")
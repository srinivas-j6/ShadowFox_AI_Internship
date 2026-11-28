import json
import os
import requests
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv(override=True)

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="NexusRAG | Enterprise Agentic Knowledge Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    .stApp { background-color: #0B0F19; color: #F1F5F9; }
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1E293B; }
    [data-testid="stSidebar"] * { color: #E2E8F0; }
    [data-testid="stHeader"] { background-color: rgba(11, 15, 25, 0.85); }
    .block-container { padding-top: 1.75rem; padding-bottom: 2.5rem; max-width: 1280px; }
    button[kind="primary"], [data-testid="baseButton-primary"] {
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 100%) !important;
        color: #FFFFFF !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important;
    }
    button[kind="primary"]:hover, [data-testid="baseButton-primary"]:hover {
        background: linear-gradient(135deg, #4338CA 0%, #4F46E5 100%) !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
    }
    button[kind="secondary"], [data-testid="baseButton-secondary"] {
        background-color: #1E293B !important; color: #E2E8F0 !important;
        border: 1px solid #334155 !important; border-radius: 8px !important;
    }
    .hero-banner {
        background: linear-gradient(135deg, #111827 0%, #1E1B4B 60%, #312E81 100%);
        padding: 1.65rem 2rem; border-radius: 14px; color: #F8FAFC; margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px -5px rgba(0, 0, 0, 0.45); border: 1px solid rgba(99, 102, 241, 0.3);
    }
    .hero-badge {
        display: inline-block; background: rgba(99, 102, 241, 0.2); color: #A5B4FC;
        font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
        padding: 0.25rem 0.75rem; border-radius: 999px; border: 1px solid rgba(129, 140, 248, 0.35); margin-bottom: 0.55rem;
    }
    .hero-title { font-size: 1.85rem; font-weight: 700; margin: 0; letter-spacing: -0.02em; color: #FFFFFF; }
    .hero-subtitle { font-size: 0.95rem; color: #CBD5E1; margin-top: 0.35rem; margin-bottom: 0; }
    div[data-testid="stMetric"] { background-color: #111827; border: 1px solid #1E293B; padding: 0.75rem 1rem; border-radius: 10px; }
    div[data-testid="stMetricValue"] { color: #F8FAFC !important; }
    div[data-testid="stMetricLabel"] { color: #94A3B8 !important; }
    .answer-box {
        background-color: #111827; color: #F1F5F9; border: 1px solid #1E293B;
        border-left: 4px solid #6366F1; border-radius: 10px; padding: 1.25rem 1.5rem;
        margin-top: 0.75rem; margin-bottom: 0.75rem; line-height: 1.65;
    }
    .rewrite-pill {
        background-color: rgba(99, 102, 241, 0.14); color: #C7D2FE;
        border: 1px solid rgba(99, 102, 241, 0.35); padding: 0.5rem 0.85rem;
        border-radius: 8px; font-size: 0.85rem; margin-bottom: 0.75rem;
    }
    .audit-footer {
        background-color: #1E293B; color: #CBD5E1; border: 1px solid #334155;
        padding: 0.55rem 0.9rem; border-radius: 8px; font-size: 0.83rem; margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []
if "query_box" not in st.session_state:
    st.session_state.query_box = ""

NODE_LABELS = {
    "rewrite_query": "1. Semantic Query Rewriting",
    "retrieve_and_rerank": "2. FAISS Vector Search & Hybrid Reranking",
    "generate_answer": "3. Grounded Response Synthesis",
    "verify_groundedness": "4. Hallucination & Citation Audit",
}

try:
    stats_resp = requests.get(f"{BACKEND_URL}/documents", timeout=3)
    stats_resp.raise_for_status()
    stats_data = stats_resp.json()
    backend_online = True
except Exception:
    backend_online = False
    stats_data = {"total_chunks": 0, "indexed_documents": []}

status_text = "API Online • FAISS Ready" if backend_online else "API Offline"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-badge">⚡ Enterprise RAG Architecture • {status_text}</div>
        <h1 class="hero-title">NexusRAG Knowledge Intelligence</h1>
        <p class="hero-subtitle">
            Multi-stage agentic retrieval pipeline powered by FastAPI, LangGraph, FAISS vector indexing, and Gemini 3.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not backend_online:
    st.error(
        f"FastAPI backend is unreachable at `{BACKEND_URL}`. "
        "Start it in Terminal 1 using: `python -m uvicorn app.main:app --reload --port 8000`"
    )
    st.stop()

with st.expander("🧭 View LangGraph Agentic Pipeline & System Architecture", expanded=False):
    mermaid_html = """
    <div style="background:#111827; border:1px solid #1E293B; border-radius:10px; padding:14px; text-align:center;">
      <div class="mermaid">
        flowchart LR
          U[User Query] --> N1[1. Rewrite Query<br/>Semantic Optimization]
          N1 --> N2[2. FAISS Search & Rerank<br/>768-d Cosine + Lexical]
          N2 --> N3[3. Grounded Generation<br/>Strict Chunk Citations]
          N3 --> N4[4. Hallucination Auditor<br/>Claim Verification]
          N4 --> R[Verified JSON / SSE Response]
          style U fill:#1E293B,stroke:#6366F1,color:#F8FAFC
          style N1 fill:#312E81,stroke:#818CF8,color:#FFFFFF
          style N2 fill:#1E1B4B,stroke:#6366F1,color:#FFFFFF
          style N3 fill:#312E81,stroke:#818CF8,color:#FFFFFF
          style N4 fill:#064E3B,stroke:#34D399,color:#FFFFFF
          style R fill:#1E293B,stroke:#6366F1,color:#F8FAFC
      </div>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
      mermaid.initialize({ startOnLoad: true, theme: 'dark' });
    </script>
    """
    components.html(mermaid_html, height=155)

with st.sidebar:
    st.markdown("### 🗂️ Knowledge Base")
    st.caption("Upload PDF, TXT, or Markdown files—or load the built-in sample policy.")

    if st.button("📋 Load Sample Enterprise Policy", use_container_width=True):
        with st.spinner("Indexing sample policy into FAISS..."):
            res = requests.post(f"{BACKEND_URL}/ingest/sample", timeout=30)
            if res.status_code == 200:
                info = res.json()
                st.session_state.suggested_questions = info.get("suggested_questions", [])
                st.success("Loaded `nexuscorp_ai_policy_2026.md`!")
                st.rerun()
            else:
                st.error(f"Sample load failed: {res.text}")

    uploads = st.file_uploader(
        "Select Documents",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    with st.expander("⚙️ Chunking Parameters", expanded=False):
        chunk_size = st.selectbox("Chunk Size (chars)", [500, 800, 1200], index=1)
        overlap = st.selectbox("Chunk Overlap (chars)", [100, 150, 200], index=1)

    if st.button("🚀 Ingest & Index Files", type="primary", disabled=not uploads, use_container_width=True):
        files_payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploads
        ]
        with st.spinner("Chunking, embedding, and indexing into FAISS..."):
            res = requests.post(
                f"{BACKEND_URL}/ingest",
                files=files_payload,
                data={"chunk_size": chunk_size, "overlap": overlap},
                timeout=60,
            )
            if res.status_code == 200:
                info = res.json()
                st.session_state.suggested_questions = info.get("suggested_questions", [])
                st.success(f"Indexed {info['chunks_added']} chunks!")
                st.rerun()
            else:
                st.error(f"Error ({res.status_code}): {res.json().get('detail', res.text)}")

    st.divider()
    st.markdown("### 📊 Vector Store Status")
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("Documents", len(stats_data["indexed_documents"]))
    col_s2.metric("FAISS Chunks", stats_data["total_chunks"])

    if stats_data["indexed_documents"]:
        st.markdown("**Indexed Files:**")
        for doc_name in stats_data["indexed_documents"]:
            st.markdown(f"- `📄 {doc_name}`")

        st.write("")
        if st.button("🗑️ Clear Vector Index", use_container_width=True):
            requests.delete(f"{BACKEND_URL}/documents", timeout=10)
            st.session_state.history = []
            st.session_state.suggested_questions = []
            st.rerun()
    else:
        st.info("No documents indexed yet. Upload files or click Load Sample Policy above.")

    st.divider()
    st.caption(f"Swagger API Docs: [{BACKEND_URL}/docs]({BACKEND_URL}/docs)")

with st.container(border=True):
    st.markdown("#### 🔍 Ask Your Knowledge Base")

    if st.session_state.suggested_questions and stats_data["total_chunks"] > 0:
        st.caption("💡 Suggested starter questions (click to populate):")
        sq_cols = st.columns(len(st.session_state.suggested_questions))
        for idx, sq in enumerate(st.session_state.suggested_questions):
            if sq_cols[idx].button(sq, key=f"sq_btn_{idx}", use_container_width=True):
                st.session_state.query_box = sq

    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        question = st.text_input(
            "Query",
            key="query_box",
            placeholder="Ask a specific question grounded in your uploaded documents...",
            label_visibility="collapsed",
        )
    with q_col2:
        scope = st.selectbox(
            "Scope",
            ["All Documents"] + stats_data["indexed_documents"],
            label_visibility="collapsed",
        )

    opt_col1, opt_col2, opt_col3 = st.columns([1.2, 1.3, 1.5])
    with opt_col1:
        top_k = st.slider("Retrieved Chunks (Top-K)", min_value=1, max_value=6, value=3)
    with opt_col2:
        rewrite_enabled = st.toggle("Enable Query Rewriting", value=True)
    with opt_col3:
        run_clicked = st.button("⚡ Execute RAG Pipeline", type="primary", use_container_width=True)

if run_clicked:
    if stats_data["total_chunks"] == 0:
        st.warning("Your FAISS index is empty. Upload a document or click Load Sample Policy in the sidebar first.")
    elif len(question.strip()) < 2:
        st.error("Please enter a valid question (minimum 2 characters).")
    else:
        with st.status("Executing 4-Stage LangGraph Agentic Pipeline...", expanded=True) as status_box:
            try:
                stream_res = requests.post(
                    f"{BACKEND_URL}/query/stream",
                    json={
                        "question": question.strip(),
                        "source_filter": scope,
                        "top_k": top_k,
                        "use_query_rewrite": rewrite_enabled,
                    },
                    stream=True,
                    timeout=90,
                )
                stream_res.raise_for_status()
                final_result = None

                for raw_line in stream_res.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data: "):
                        continue
                    event_payload = json.loads(raw_line[6:])
                    if event_payload.get("event") == "node_complete":
                        node_key = event_payload.get("node", "")
                        label = NODE_LABELS.get(node_key, node_key)
                        st.write(f"✅ Completed: **{label}**")
                    elif event_payload.get("event") == "final":
                        final_result = event_payload.get("data")

                if final_result:
                    status_box.update(
                        label=f"Pipeline Completed in {final_result['latency_seconds']}s",
                        state="complete",
                        expanded=False,
                    )
                    st.session_state.history.insert(0, final_result)
                else:
                    status_box.update(label="Pipeline finished without payload", state="error")
            except Exception as e:
                status_box.update(label="Pipeline Execution Failed", state="error")
                st.error(f"Stream Error: {str(e)}")

if st.session_state.history:
    st.write("")
    h1, h2, h3, h4 = st.columns([3.2, 1.1, 1.1, 0.9])
    with h1:
        st.markdown(f"### 📑 Grounded Responses & Pipeline Trace ({len(st.session_state.history)})")
    with h2:
        md_report = "# NexusRAG — Groundedness & Citation Audit Report\n\n" + "\n---\n\n".join(
            f"### Question: {item['original_question']}\n"
            f"- **Rewritten Query:** `{item['rewritten_question']}`\n"
            f"- **Confidence Tier:** {item['confidence_level']} | **Groundedness Verified:** {item['groundedness_verified']} | **Latency:** {item['latency_seconds']}s\n"
            f"- **Auditor Note:** {item['grounding_notes']}\n\n"
            f"#### Grounded Answer\n{item['answer']}\n"
            for item in st.session_state.history
        )
        st.download_button(
            "📥 Export (.md)",
            data=md_report,
            file_name="nexusrag_audit_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with h3:
        st.download_button(
            "📥 Export (.json)",
            data=json.dumps(st.session_state.history, indent=2),
            file_name="nexusrag_audit_trace.json",
            mime="application/json",
            use_container_width=True,
        )
    with h4:
        if st.button("Clear Feed", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    for idx, item in enumerate(st.session_state.history):
        with st.container(border=True):
            st.markdown(f"#### ❓ {item['original_question']}")

            if item["rewritten_question"] != item["original_question"]:
                st.markdown(
                    f'<div class="rewrite-pill">🔄 <strong>Semantic Query Rewrite:</strong> {item["rewritten_question"]}</div>',
                    unsafe_allow_html=True,
                )

            m1, m2, m3, m4 = st.columns(4)
            conf_badge = "🟢 High" if item["confidence_level"] == "High" else ("🟡 Medium" if item["confidence_level"] == "Medium" else "🔴 Low")
            audit_badge = "✅ Verified" if item["groundedness_verified"] else "⚠️ Flagged"

            m1.metric("Confidence Tier", conf_badge)
            m2.metric("Grounding Audit", audit_badge)
            m3.metric("Evidence Chunks", len(item["retrieved_chunks"]))
            m4.metric("Execution Time", f"{item['latency_seconds']}s")

            st.markdown(f'<div class="answer-box">{item["answer"]}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="audit-footer">🛡️ <strong>Hallucination Auditor:</strong> {item["grounding_notes"]}</div>',
                unsafe_allow_html=True,
            )

            if item["retrieved_chunks"]:
                st.write("")
                with st.expander(f"🔎 Inspect {len(item['retrieved_chunks'])} Reranked Source Citations", expanded=(idx == 0)):
                    for ch in item["retrieved_chunks"]:
                        st.markdown(
                            f"**`{ch['chunk_id']}`** • *{ch['page_or_section']}* — "
                            f"Vector Score: `{ch['vector_score']}` | Hybrid Rerank: `{ch['rerank_score']}`"
                        )
                        st.info(ch["text"])

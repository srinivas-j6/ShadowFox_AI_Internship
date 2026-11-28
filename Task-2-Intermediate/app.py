import os
import streamlit as st
from dotenv import load_dotenv
from google.genai.errors import APIError
from rag_engine import (
    extract_text_from_file,
    chunk_text,
    get_embeddings,
    generate_sample_questions,
    retrieve_top_chunks,
    get_confidence_label,
    generate_grounded_answer,
)

load_dotenv(override=True)

st.set_page_config(
    page_title="DocuMind RAG | Document Q&A Assistant",
    page_icon="📄",
    layout="wide",
)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "suggested_questions" not in st.session_state:
    st.session_state.suggested_questions = []
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

st.title("📄 DocuMind RAG — Document-Based Q&A Assistant")
st.caption(
    "Upload PDF, TXT, or Markdown documents, configure chunking & vector search, "
    "and ask grounded questions with source citations and confidence scores."
)

if not API_KEY or API_KEY == "your_actual_gemini_api_key_here":
    st.error("⚠️ Valid `GEMINI_API_KEY` not found. Please set it in your `.env` file and restart the app.")
    st.stop()

# ---------------------------------------------------------
# STEP 1: DOCUMENT UPLOAD & VECTOR INDEXING
# ---------------------------------------------------------
with st.container(border=True):
    st.subheader("1. Upload & Index Documents")
    col1, col2, col3, col4 = st.columns([3, 1, 1, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, or MD files:",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
    with col2:
        chunk_size = st.selectbox("Chunk Size:", [500, 800, 1200], index=1)
    with col3:
        overlap = st.selectbox("Overlap:", [100, 150, 200], index=1)
    with col4:
        top_k = st.slider("Top-K Chunks:", min_value=1, max_value=5, value=3)

    if st.button("⚙️ Process & Embed Documents", type="primary", disabled=not uploaded_files):
        all_chunks = []
        processed_names = []
        combined_preview = []
        with st.spinner("Extracting text, chunking, and generating 768-d Gemini embeddings..."):
            try:
                for file in uploaded_files:
                    raw_text = extract_text_from_file(file)
                    combined_preview.append(raw_text[:1000])
                    file_chunks = chunk_text(
                        raw_text,
                        source_name=file.name,
                        chunk_size=chunk_size,
                        overlap=overlap,
                    )
                    all_chunks.extend(file_chunks)
                    processed_names.append(file.name)

                texts_to_embed = [c["text"] for c in all_chunks]
                embeddings_matrix = get_embeddings(API_KEY, texts_to_embed)
                sample_qs = generate_sample_questions(API_KEY, "\n".join(combined_preview))

                st.session_state.chunks = all_chunks
                st.session_state.embeddings = embeddings_matrix
                st.session_state.indexed_files = processed_names
                st.session_state.suggested_questions = sample_qs
                st.session_state.qa_history = []
                st.success(
                    f"✅ Indexed **{len(processed_names)}** file(s) into **{len(all_chunks)}** searchable chunks "
                    f"(size: `{chunk_size}`, overlap: `{overlap}`)!"
                )
            except APIError as e:
                st.error(f"Gemini Embedding API Error ({e.code}): {e.message}")
            except Exception as e:
                st.error(f"Document Processing Error: {str(e)}")

if st.session_state.indexed_files:
    st.info(
        f"📚 **Active Knowledge Base:** {', '.join(st.session_state.indexed_files)} "
        f"({len(st.session_state.chunks)} chunks indexed)"
    )

# ---------------------------------------------------------
# STEP 2: QUESTION ANSWERING & DOCUMENT FILTERING
# ---------------------------------------------------------
st.subheader("2. Ask Questions Grounded in Your Documents")

if st.session_state.suggested_questions:
    st.caption("💡 Suggested starter questions (click to fill):")
    q_cols = st.columns(len(st.session_state.suggested_questions))
    for idx, sq in enumerate(st.session_state.suggested_questions):
        if q_cols[idx].button(sq, key=f"sq_btn_{idx}", use_container_width=True):
            st.session_state.query_input = sq

col_q, col_filter = st.columns([3, 1])
with col_q:
    query = st.text_input(
        "Enter your question:",
        key="query_input",
        placeholder="e.g., What are the main requirements listed in the uploaded document?",
    )
with col_filter:
    doc_options = ["All Documents"] + st.session_state.indexed_files
    selected_doc = st.selectbox("Search Scope:", doc_options)

if st.button("🔍 Search & Answer", type="primary"):
    if st.session_state.embeddings is None or not st.session_state.chunks:
        st.warning("Please upload and click **Process & Embed Documents** before asking a question.")
    elif not query.strip():
        st.error("Validation Error: Please enter a non-empty question.")
    else:
        with st.spinner("Retrieving relevant sections and generating grounded answer..."):
            try:
                retrieved = retrieve_top_chunks(
                    api_key=API_KEY,
                    query=query.strip(),
                    chunks=st.session_state.chunks,
                    chunk_embeddings=st.session_state.embeddings,
                    top_k=top_k,
                    source_filter=selected_doc,
                )
                answer = generate_grounded_answer(API_KEY, query.strip(), retrieved)

                top_score = retrieved[0]["score"] if retrieved else 0.0
                conf_label, conf_icon = get_confidence_label(top_score)

                st.session_state.qa_history.insert(0, {
                    "question": query.strip(),
                    "scope": selected_doc,
                    "answer": answer,
                    "confidence": f"{conf_icon} {conf_label} (Top Similarity: {top_score})" if retrieved else "🔴 No Match",
                    "retrieved": retrieved,
                })
            except APIError as e:
                st.error(f"Gemini API Error ({e.code}): {e.message}")
            except Exception as e:
                st.error(f"Error generating answer: {str(e)}")

# ---------------------------------------------------------
# STEP 3: Q&A RESULTS FEED & SESSION EXPORT
# ---------------------------------------------------------
if st.session_state.qa_history:
    st.divider()
    h_col1, h_col2, h_col3 = st.columns([3, 1, 1])
    with h_col1:
        st.subheader(f"💬 Q&A Results ({len(st.session_state.qa_history)})")
    with h_col2:
        report_md = "# DocuMind RAG — Q&A Session Report\n\n" + "\n---\n\n".join(
            f"### Q: {item['question']}\n"
            f"- **Search Scope:** {item['scope']}\n"
            f"- **Retrieval Confidence:** {item['confidence']}\n\n"
            f"{item['answer']}\n"
            for item in st.session_state.qa_history
        )
        st.download_button(
            "📥 Export Q&A (.md)",
            data=report_md,
            file_name="documind_qa_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with h_col3:
        if st.button("🗑️ Clear Q&A", use_container_width=True):
            st.session_state.qa_history = []
            st.rerun()

    for idx, item in enumerate(st.session_state.qa_history):
        with st.container(border=True):
            st.markdown(f"**❓ Question:** {item['question']}")
            st.caption(f"Scope: `{item['scope']}` | Retrieval Confidence: **{item['confidence']}**")
            st.markdown(item["answer"])

            if item["retrieved"]:
                with st.expander(f"📑 View {len(item['retrieved'])} Retrieved Supporting Chunk(s)", expanded=(idx == 0)):
                    for chunk in item["retrieved"]:
                        st.markdown(f"**{chunk['chunk_id']}** — Cosine Similarity: `{chunk['score']}`")
                        st.write(chunk["text"])
                        st.markdown("---")

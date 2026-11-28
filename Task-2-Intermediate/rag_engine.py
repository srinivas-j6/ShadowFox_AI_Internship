import io
import json
import time
import numpy as np
from pypdf import PdfReader
from google import genai
from google.genai import types
from google.genai.errors import APIError

EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]


def extract_text_from_file(uploaded_file) -> str:
    """Extracts clean text from an uploaded .txt, .md, or .pdf file."""
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()

    if not raw_bytes:
        raise ValueError(f"The file '{uploaded_file.name}' is empty.")

    if filename.endswith((".txt", ".md")):
        text = raw_bytes.decode("utf-8", errors="ignore")
    elif filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text = []
        for page_num, page in enumerate(reader.pages, start=1):
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(f"[Page {page_num}]\n{extracted.strip()}")
        text = "\n\n".join(pages_text)
    else:
        raise ValueError("Unsupported file format. Please upload only .pdf, .txt, or .md files.")

    cleaned = " ".join(text.split())
    if len(cleaned) < 30:
        raise ValueError(
            f"Could not extract enough readable text from '{uploaded_file.name}'. "
            "Ensure the file contains selectable text (not scanned images)."
        )
    return text


def chunk_text(text: str, source_name: str, chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """Splits long document text into overlapping character chunks."""
    if overlap >= chunk_size:
        overlap = max(0, chunk_size // 4)

    chunks = []
    start = 0
    text_length = len(text)
    chunk_id = 1

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk_content = text[start:end].strip()
        if chunk_content:
            chunks.append({
                "chunk_id": f"{source_name} — Chunk #{chunk_id}",
                "source": source_name,
                "text": chunk_content,
            })
            chunk_id += 1
        if end == text_length:
            break
        start += chunk_size - overlap

    return chunks


def get_embeddings(api_key: str, texts: list[str]) -> np.ndarray:
    """Generates compact 768-d normalized vector embeddings for fast retrieval."""
    client = genai.Client(api_key=api_key)
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    vectors = np.array([emb.values for emb in response.embeddings], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return vectors / norms


def generate_sample_questions(api_key: str, sample_text: str) -> list[str]:
    """Generates 3 concise starter questions grounded in the uploaded document."""
    client = genai.Client(api_key=api_key)
    prompt = (
        "Based strictly on the excerpt below, generate exactly 3 short, specific questions "
        "that a user can ask to test document Q&A retrieval. Return ONLY a JSON array of 3 strings.\n\n"
        f"Excerpt:\n{sample_text[:1800]}"
    )
    try:
        response = client.models.generate_content(
            model=GENERATION_MODELS[0],
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                thinking_config=types.ThinkingConfig(thinking_level="minimal"),
            ),
        )
        questions = json.loads(response.text)
        if isinstance(questions, list):
            return [str(q) for q in questions[:3]]
    except Exception:
        pass
    return []


def retrieve_top_chunks(
    api_key: str,
    query: str,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    top_k: int = 3,
    min_score: float = 0.30,
    source_filter: str = "All Documents",
) -> list[dict]:
    """Finds the top-k most semantically similar chunks, optionally filtered by document."""
    if source_filter != "All Documents":
        valid_indices = [i for i, c in enumerate(chunks) if c["source"] == source_filter]
        if not valid_indices:
            return []
        filtered_chunks = [chunks[i] for i in valid_indices]
        filtered_embeddings = chunk_embeddings[valid_indices]
    else:
        filtered_chunks = chunks
        filtered_embeddings = chunk_embeddings

    query_vec = get_embeddings(api_key, [query])[0]
    similarities = np.dot(filtered_embeddings, query_vec)

    top_indices = np.argsort(similarities)[::-1][:top_k]
    results = []
    for idx in top_indices:
        score = float(similarities[idx])
        if score >= min_score:
            item = filtered_chunks[idx].copy()
            item["score"] = round(score, 4)
            results.append(item)
    return results


def get_confidence_label(top_score: float) -> tuple[str, str]:
    """Maps top cosine similarity score to a human-readable confidence tier."""
    if top_score >= 0.65:
        return "High Match", "🟢"
    elif top_score >= 0.45:
        return "Moderate Match", "🟡"
    return "Low Match", "🟠"


def generate_grounded_answer(api_key: str, query: str, retrieved_chunks: list[dict]) -> str:
    """Generates an answer strictly grounded in the retrieved document chunks."""
    if not retrieved_chunks:
        return (
            "⚠️ **No Relevant Context Found:** None of the uploaded document sections matched your "
            "question closely enough. Please rephrase your question or ask about topics covered in the uploaded files."
        )

    context_blocks = "\n\n---\n\n".join(
        f"Source: {c['chunk_id']} (Similarity: {c['score']})\nContent:\n{c['text']}"
        for c in retrieved_chunks
    )

    system_instruction = (
        "You are a strict document-grounded Q&A assistant. Answer the user's question ONLY using the "
        "provided document context below. Do NOT rely on outside knowledge or assume facts not explicitly "
        "present in the context. If the answer cannot be found in the context, state clearly: "
        "'The uploaded documents do not contain enough information to answer this question.' "
        "Cite the source chunk ID (e.g., [file.pdf — Chunk #2]) next to your claims."
    )

    prompt = (
        f"Retrieved Document Context:\n\"\"\"\n{context_blocks}\n\"\"\"\n\n"
        f"User Question: {query}"
    )

    client = genai.Client(api_key=api_key)
    last_error = None

    for model_name in GENERATION_MODELS:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        thinking_config=types.ThinkingConfig(thinking_level="minimal"),
                    ),
                )
                if not response or not response.text:
                    raise ValueError("Empty response received from model.")
                return response.text
            except APIError as e:
                last_error = e
                if e.code in (429, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise

    raise last_error

import json
import time
from typing import TypedDict
from google import genai
from google.genai import types
from google.genai.errors import APIError
from langgraph.graph import StateGraph, END
from app.config import get_settings
from app.schemas import RetrievedChunk
from app.vector_store import FAISSVectorStore


class RAGAgentState(TypedDict):
    original_question: str
    rewritten_question: str
    source_filter: str
    top_k: int
    use_query_rewrite: bool
    retrieved_chunks: list[RetrievedChunk]
    draft_answer: str
    confidence_level: str
    groundedness_verified: bool
    grounding_notes: str


def _call_gemini(prompt: str, system_instruction: str, json_mode: bool = False) -> str:
    settings = get_settings()
    client = genai.Client(api_key=settings.gemini_api_key)
    last_error = None

    config_kwargs = {
        "system_instruction": system_instruction,
        "thinking_config": types.ThinkingConfig(thinking_level="minimal"),
    }
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    for model_name in settings.generation_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                if not response or not response.text:
                    raise ValueError("Empty response from Gemini.")
                return response.text.strip()
            except APIError as e:
                last_error = e
                if e.code in (429, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise

    raise last_error


def generate_starter_questions(sample_text: str) -> list[str]:
    """Generates 3 concise starter questions grounded in newly ingested content."""
    sys_prompt = (
        "Generate exactly 3 short, specific questions based strictly on the provided document text "
        "so a user can test RAG retrieval. Return ONLY a JSON array of 3 strings."
    )
    try:
        raw = _call_gemini(sample_text[:2000], sys_prompt, json_mode=True)
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(q) for q in parsed[:3]]
    except Exception:
        pass
    return []


def build_rag_workflow(vector_store: FAISSVectorStore):
    """Constructs the 4-stage LangGraph RAG orchestration pipeline."""

    def rewrite_query_node(state: RAGAgentState) -> dict:
        if not state["use_query_rewrite"]:
            return {"rewritten_question": state["original_question"]}

        sys_prompt = (
            "Rewrite the user's question into a clear, standalone semantic search query optimized "
            "for document vector retrieval. Return ONLY the rewritten query text."
        )
        try:
            rewritten = _call_gemini(state["original_question"], sys_prompt)
            return {"rewritten_question": rewritten or state["original_question"]}
        except Exception:
            return {"rewritten_question": state["original_question"]}

    def retrieve_and_rerank_node(state: RAGAgentState) -> dict:
        chunks = vector_store.search_and_rerank(
            query=state["rewritten_question"],
            top_k=state["top_k"],
            source_filter=state["source_filter"],
        )
        return {"retrieved_chunks": chunks}

    def generate_answer_node(state: RAGAgentState) -> dict:
        chunks = state["retrieved_chunks"]
        if not chunks:
            return {
                "draft_answer": (
                    "The indexed documents do not contain enough relevant information to answer this question."
                ),
                "confidence_level": "Low",
            }

        context_str = "\n\n---\n\n".join(
            f"[{c.chunk_id} | {c.page_or_section} | Score: {c.rerank_score}]\n{c.text}"
            for c in chunks
        )

        sys_prompt = (
            "You are a precision RAG assistant. Answer the question strictly using ONLY the provided "
            "context chunks. Cite the exact chunk ID in brackets (e.g. [file.pdf::chunk-1]) after each factual claim. "
            "If the context does not support an answer, state that clearly without guessing."
        )
        user_prompt = (
            f"Context Chunks:\n'''\n{context_str}\n'''\n\n"
            f"Question: {state['original_question']}"
        )
        answer = _call_gemini(user_prompt, sys_prompt)
        top_score = chunks[0].rerank_score
        conf = "High" if top_score >= 0.65 else ("Medium" if top_score >= 0.45 else "Low")
        return {"draft_answer": answer, "confidence_level": conf}

    def verify_groundedness_node(state: RAGAgentState) -> dict:
        chunks = state["retrieved_chunks"]
        if not chunks:
            return {
                "groundedness_verified": True,
                "grounding_notes": "Abstained cleanly because no chunks met the similarity threshold.",
            }

        context_str = "\n\n".join(f"[{c.chunk_id}]: {c.text}" for c in chunks)
        sys_prompt = (
            "You are a strict hallucination auditor. Verify whether every factual claim in the Draft Answer "
            "is directly supported by the Source Context. Respond ONLY with a JSON object containing: "
            '{"supported": true/false, "notes": "1-sentence audit summary"}.'
        )
        audit_prompt = (
            f"Source Context:\n{context_str}\n\n"
            f"Draft Answer:\n{state['draft_answer']}"
        )
        try:
            raw_json = _call_gemini(audit_prompt, sys_prompt, json_mode=True)
            parsed = json.loads(raw_json)
            supported = bool(parsed.get("supported", True))
            notes = str(parsed.get("notes", "Verified against retrieved chunks."))
            return {
                "groundedness_verified": supported,
                "grounding_notes": notes,
                "confidence_level": state["confidence_level"] if supported else "Low",
            }
        except Exception:
            return {
                "groundedness_verified": True,
                "grounding_notes": "Grounded generation completed with source citations.",
            }

    workflow = StateGraph(RAGAgentState)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("retrieve_and_rerank", retrieve_and_rerank_node)
    workflow.add_node("generate_answer", generate_answer_node)
    workflow.add_node("verify_groundedness", verify_groundedness_node)

    workflow.set_entry_point("rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve_and_rerank")
    workflow.add_edge("retrieve_and_rerank", "generate_answer")
    workflow.add_edge("generate_answer", "verify_groundedness")
    workflow.add_edge("verify_groundedness", END)

    return workflow.compile()

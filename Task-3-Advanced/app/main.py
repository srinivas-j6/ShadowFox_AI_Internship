import json
import time
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from app.agent_graph import build_rag_workflow, generate_starter_questions
from app.ingestion import create_chunks
from app.schemas import IndexStatsResponse, IngestResponse, QueryRequest, QueryResponse
from app.vector_store import FAISSVectorStore

app = FastAPI(
    title="NexusRAG Production API",
    description="Modular LangGraph + FAISS + FastAPI RAG System for ShadowFox AI Engineer Advanced Task",
    version="2.0.0",
)

vector_store = FAISSVectorStore()
rag_agent = build_rag_workflow(vector_store)

SAMPLE_ENTERPRISE_POLICY = """# NexusCorp Enterprise AI Governance & Remote Work Policy (2026)

## 1. Remote & Hybrid Work Guidelines
Employees in Engineering, AI Research, and Product teams may work remotely up to 4 days per week, with Wednesday designated as the core in-office collaboration day. Core working hours across all time zones are 10:00 AM to 3:00 PM IST. Equipment stipends of INR 45,000 are provided every 3 years for home office upgrades.

## 2. Generative AI & Data Security Compliance
All internal Retrieval-Augmented Generation (RAG) deployments must enforce strict source grounding and citation logging. Customer Personally Identifiable Information (PII) must never be sent to external LLM endpoints without redaction. API keys must be stored in environment variables (.env) and rotated every 90 days.

## 3. Incident Escalation & SLA Targets
Critical production AI service outages (Severity 1) require an initial response within 15 minutes and full root-cause resolution within 2 hours. Standard model latency for interactive RAG queries must remain under 3.5 seconds at the 95th percentile (P95).
"""


@app.get("/health")
def health_check():
    return {"status": "healthy", "indexed_chunks": vector_store.index.ntotal}


@app.get("/documents", response_model=IndexStatsResponse)
def get_indexed_documents():
    return IndexStatsResponse(
        total_chunks=len(vector_store.chunks),
        indexed_documents=vector_store.list_documents(),
    )


@app.delete("/documents")
def clear_knowledge_base():
    vector_store.clear()
    return {"status": "cleared", "message": "FAISS index and metadata removed."}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(800),
    overlap: int = Form(150),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    all_new_chunks = []
    processed_files = []

    try:
        for upload in files:
            raw_bytes = await upload.read()
            file_chunks = create_chunks(
                filename=upload.filename,
                raw_bytes=raw_bytes,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_new_chunks.extend(file_chunks)
            processed_files.append(upload.filename)

        added = vector_store.add_chunks(all_new_chunks)
        sample_preview = "\n".join(c.text for c in all_new_chunks[:3])
        suggestions = generate_starter_questions(sample_preview)

        return IngestResponse(
            status="success",
            files_processed=processed_files,
            chunks_added=added,
            total_indexed_chunks=len(vector_store.chunks),
            suggested_questions=suggestions,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")


@app.post("/ingest/sample", response_model=IngestResponse)
def ingest_sample_policy():
    """Loads a built-in Markdown policy document into FAISS for instant one-click demos."""
    try:
        filename = "nexuscorp_ai_policy_2026.md"
        file_chunks = create_chunks(
            filename=filename,
            raw_bytes=SAMPLE_ENTERPRISE_POLICY.encode("utf-8"),
            chunk_size=600,
            overlap=100,
        )
        added = vector_store.add_chunks(file_chunks)
        suggestions = [
            "What is the equipment stipend and core working hours for remote employees?",
            "How often must API keys be rotated under the AI data security policy?",
            "What is the P95 latency SLA target and Severity 1 resolution time?",
        ]
        return IngestResponse(
            status="success",
            files_processed=[filename],
            chunks_added=added,
            total_indexed_chunks=len(vector_store.chunks),
            suggested_questions=suggestions,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sample ingestion error: {str(e)}")


@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest):
    if vector_store.index.ntotal == 0:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Please ingest at least one document first.",
        )

    start_time = time.perf_counter()
    try:
        final_state = rag_agent.invoke({
            "original_question": payload.question.strip(),
            "rewritten_question": payload.question.strip(),
            "source_filter": payload.source_filter,
            "top_k": payload.top_k,
            "use_query_rewrite": payload.use_query_rewrite,
            "retrieved_chunks": [],
            "draft_answer": "",
            "confidence_level": "Low",
            "groundedness_verified": False,
            "grounding_notes": "",
        })
        elapsed = round(time.perf_counter() - start_time, 2)

        return QueryResponse(
            original_question=final_state["original_question"],
            rewritten_question=final_state["rewritten_question"],
            answer=final_state["draft_answer"],
            confidence_level=final_state["confidence_level"],
            groundedness_verified=final_state["groundedness_verified"],
            grounding_notes=final_state["grounding_notes"],
            latency_seconds=elapsed,
            retrieved_chunks=final_state["retrieved_chunks"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline failure: {str(e)}")


@app.post("/query/stream")
def query_rag_stream(payload: QueryRequest):
    """Streams LangGraph node execution progress and final answer via SSE."""
    if vector_store.index.ntotal == 0:
        raise HTTPException(status_code=400, detail="Knowledge base is empty.")

    def event_generator():
        start_time = time.perf_counter()
        initial_state = {
            "original_question": payload.question.strip(),
            "rewritten_question": payload.question.strip(),
            "source_filter": payload.source_filter,
            "top_k": payload.top_k,
            "use_query_rewrite": payload.use_query_rewrite,
            "retrieved_chunks": [],
            "draft_answer": "",
            "confidence_level": "Low",
            "groundedness_verified": False,
            "grounding_notes": "",
        }
        merged_state = dict(initial_state)

        for step_output in rag_agent.stream(initial_state):
            for node_name, node_data in step_output.items():
                merged_state.update(node_data)
                yield f"data: {json.dumps({'event': 'node_complete', 'node': node_name})}\n\n"

        elapsed = round(time.perf_counter() - start_time, 2)
        final_payload = QueryResponse(
            original_question=merged_state["original_question"],
            rewritten_question=merged_state["rewritten_question"],
            answer=merged_state["draft_answer"],
            confidence_level=merged_state["confidence_level"],
            groundedness_verified=merged_state["groundedness_verified"],
            grounding_notes=merged_state["grounding_notes"],
            latency_seconds=elapsed,
            retrieved_chunks=merged_state["retrieved_chunks"],
        )
        yield f"data: {json.dumps({'event': 'final', 'data': final_payload.model_dump()})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# NexusRAG v2 — Production-Style Agentic RAG System (ShadowFox AI Engineer Task 3)

A modular, containerized Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **Pydantic**, **LangGraph**, **FAISS**, **Streamlit**, **Docker**, and the **Google Gemini API (`google-genai`)** for grounded Q&A over **PDF**, **TXT**, and **Markdown** documents.

## System Architecture & Features
1. **Typed Backend API (`app/main.py` & `app/schemas.py`)**: FastAPI REST service with strict Pydantic request/response schemas, health checks, document management, one-click sample dataset loading, suggested starter questions, and Server-Sent Events (SSE) real-time node streaming (`/query/stream`).
2. **Multi-Format Ingestion & FAISS Vector Store (`app/ingestion.py` & `app/vector_store.py`)**: Parses `.pdf`, `.txt`, and `.md` files into overlapping chunks with metadata, embeds them into 768-d L2-normalized vectors via `gemini-embedding-001`, and persists them to a local **FAISS** (`IndexFlatIP`) store.
3. **Multi-Step Agentic Workflow (`app/agent_graph.py`)**: A 4-node **LangGraph** state machine:
   - **Node 1 (`rewrite_query`)**: Optimizes vague user queries for semantic vector retrieval.
   - **Node 2 (`retrieve_and_rerank`)**: Performs document-scoped FAISS similarity search followed by lexical-semantic hybrid reranking.
   - **Node 3 (`generate_answer`)**: Generates grounded answers with inline source citations using `gemini-3.5-flash-lite` / `gemini-3.8-flash`.
   - **Node 4 (`verify_groundedness`)**: Audits the draft answer against retrieved chunks to assign a confidence tier (`High`, `Medium`, `Low`) and prevent unsupported hallucinations.
4. **Enterprise Observability UI (`app/frontend.py`)**: Unified Midnight Slate & Indigo Streamlit dashboard with live SSE LangGraph execution trace, interactive Mermaid architecture diagram, one-click sample knowledge base, auto-generated starter questions, and Markdown/JSON audit report exports.
5. **Containerized Deployment (`Dockerfile` & `docker-compose.yml`)**: One-command multi-container setup for reproducible local or cloud deployment.

## Quick Start (Local Python)
1. Open `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=AIzaSyYourActualKeyHere
   ```
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Start the **FastAPI backend** (Terminal 1):
   ```bash
   python -m uvicorn app.main:app --reload --port 8000
   ```
4. Start the **Streamlit UI** (Terminal 2):
   ```bash
   python -m streamlit run app/frontend.py
   ```

## Quick Start (Docker Compose)
```bash
docker compose up --build
```
- **Frontend UI**: `http://localhost:8501`
- **FastAPI Swagger Docs**: `http://localhost:8000/docs`

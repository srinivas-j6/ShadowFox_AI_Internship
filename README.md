# ShadowFox AI Engineer Internship — Complete Portfolio

This repository contains my end-to-end implementations across all three difficulty tiers (**Beginner**, **Intermediate**, and **Advanced**) for the **ShadowFox AI Engineer Internship** [cite: 22].

---

## Repository Structure

```text
ShadowFox-AI-Internship/
├── .gitignore
├── README.md
├── Task-1-Beginner/          # AI Student Utility Suite (Notes Summarizer & Interactive Quiz Generator)
├── Task-2-Intermediate/      # DocuMind RAG (Semantic Document Q&A with Citations & Confidence Scoring)
└── Task-3-Advanced/          # NexusRAG (Production FastAPI + LangGraph + FAISS + Docker Agentic RAG)
```

---

## Project Overview

### 1. `Task-1-Beginner/` — AI Student Utility Suite
A foundational Generative AI web application built with **Streamlit** and the **Google Gemini API (`google-genai`)** that transforms raw lecture notes and study material into structured summaries, key takeaways, and interactive practice quizzes [cite: 22].
* **Key Stack:** Python, Streamlit, `google-genai`, `python-dotenv` [cite: 22]
* **Run Locally:**
  ```bash
  cd Task-1-Beginner
  pip install -r requirements.txt
  cp .env.example .env   # Add your GEMINI_API_KEY
  streamlit run app.py
  ```

### 2. `Task-2-Intermediate/` — DocuMind RAG Assistant
A document-grounded Retrieval-Augmented Generation (RAG) system supporting multi-format ingestion (`.pdf`, `.txt`, `.md`), overlapping text chunking, dense vector embeddings (`gemini-embedding-001`), cosine-similarity retrieval, inline source citations, confidence tiers, and session export [cite: 22].
* **Key Stack:** Python, Streamlit, NumPy, PyPDF, Google Gemini Embeddings & Generation [cite: 22]
* **Run Locally:**
  ```bash
  cd Task-2-Intermediate
  pip install -r requirements.txt
  cp .env.example .env   # Add your GEMINI_API_KEY
  streamlit run app.py
  ```

### 3. `Task-3-Advanced/` — NexusRAG (Production Agentic RAG System)
A modular, containerized, enterprise-grade RAG architecture featuring a typed REST API, persistent vector database, multi-node agentic orchestration, real-time Server-Sent Events (SSE) streaming, and automated hallucination auditing [cite: 22].
* **Key Stack:** FastAPI, Pydantic, LangGraph, FAISS, Streamlit, Docker & Docker Compose, Google Gemini API [cite: 22]
* **Architecture Highlights:**
  1. **Query Rewriting Node:** Optimizes user queries for semantic vector retrieval.
  2. **FAISS Search & Hybrid Reranking Node:** Performs 768-d L2-normalized cosine similarity search combined with lexical overlap reranking.
  3. **Grounded Synthesis Node:** Generates answers strictly from retrieved context with exact `[chunk-id]` citations.
  4. **Hallucination Auditor Node:** Verifies every factual claim against source chunks and assigns a confidence tier.
* **Run Locally (Two Terminals):**
  ```bash
  cd Task-3-Advanced
  pip install -r requirements.txt
  cp .env.example .env   # Add your GEMINI_API_KEY

  # Terminal 1 (FastAPI Backend + Swagger Docs at http://localhost:8000/docs)
  uvicorn app.main:app --reload --port 8000

  # Terminal 2 (Streamlit Observability UI at http://localhost:8501)
  streamlit run app/frontend.py
  ```
* **Run via Docker Compose:**
  ```bash
  cd Task-3-Advanced
  docker compose up --build
  ```

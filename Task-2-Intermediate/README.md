# DocuMind RAG — Document-Based Q&A Assistant (ShadowFox AI Engineer Task 2)

A retrieval-augmented generation (RAG) assistant built with **Python**, **Streamlit**, **NumPy**, **PyPDF**, and the **Google Gemini API (`google-genai`)** for grounded question answering over uploaded `.pdf`, `.txt`, and `.md` documents.

## Upgraded Features & Workflow
1. **Multi-Format Ingestion**: Extracts text from `.pdf`, `.txt`, and `.md` files with validation for empty or unreadable documents.
2. **Configurable Overlapping Chunking**: Supports custom chunk sizes (`500`, `800`, `1200` chars) and chunk overlaps (`100`, `150`, `200` chars) to preserve context across section boundaries.
3. **Compact 768-d Vector Embeddings**: Uses `gemini-embedding-001` (`output_dimensionality=768`) with L2 normalization for fast cosine similarity search.
4. **Document-Scoped Retrieval & Confidence Badges**: Filter searches to a single document or across all indexed files, displaying similarity scores and confidence badges (`High Match`, `Moderate Match`, `Low Match`).
5. **One-Click Suggested Questions & Q&A Session Export**: Automatically generates 3 starter questions upon indexing and lets you export your full Q&A session with citations as a Markdown report.

## Setup & Running Locally
1. Open `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=AIzaSyYourActualKeyHere
   ```
2. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   python -m streamlit run app.py
   ```

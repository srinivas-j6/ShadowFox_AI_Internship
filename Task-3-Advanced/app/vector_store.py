import json
import os
import faiss
import numpy as np
from google import genai
from google.genai import types
from app.config import get_settings
from app.schemas import DocumentChunk, RetrievedChunk


class FAISSVectorStore:
    def __init__(self):
        self.settings = get_settings()
        self.dim = self.settings.embedding_dim
        self.index: faiss.IndexFlatIP = faiss.IndexFlatIP(self.dim)
        self.chunks: list[DocumentChunk] = []
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.settings.index_path) and os.path.exists(self.settings.metadata_path):
            try:
                self.index = faiss.read_index(self.settings.index_path)
                with open(self.settings.metadata_path, "r", encoding="utf-8") as f:
                    raw_items = json.load(f)
                self.chunks = [DocumentChunk(**item) for item in raw_items]
            except Exception:
                self.index = faiss.IndexFlatIP(self.dim)
                self.chunks = []

    def _save(self) -> None:
        os.makedirs(self.settings.data_dir, exist_ok=True)
        faiss.write_index(self.index, self.settings.index_path)
        with open(self.settings.metadata_path, "w", encoding="utf-8") as f:
            json.dump([c.model_dump() for c in self.chunks], f, indent=2)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not self.settings.gemini_api_key or self.settings.gemini_api_key == "your_actual_gemini_api_key_here":
            raise RuntimeError("Valid GEMINI_API_KEY is missing in .env")

        client = genai.Client(api_key=self.settings.gemini_api_key)
        response = client.models.embed_content(
            model=self.settings.embedding_model,
            contents=texts,
            config=types.EmbedContentConfig(output_dimensionality=self.dim),
        )
        vectors = np.array([emb.values for emb in response.embeddings], dtype=np.float32)
        faiss.normalize_L2(vectors)
        return vectors

    def add_chunks(self, new_chunks: list[DocumentChunk]) -> int:
        if not new_chunks:
            return 0
        incoming_sources = {c.source for c in new_chunks}
        retained = [c for c in self.chunks if c.source not in incoming_sources]

        all_chunks = retained + new_chunks
        vectors = self.embed_texts([c.text for c in all_chunks])

        fresh_index = faiss.IndexFlatIP(self.dim)
        fresh_index.add(vectors)

        self.index = fresh_index
        self.chunks = all_chunks
        self._save()
        return len(new_chunks)

    def clear(self) -> None:
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks = []
        if os.path.exists(self.settings.index_path):
            os.remove(self.settings.index_path)
        if os.path.exists(self.settings.metadata_path):
            os.remove(self.settings.metadata_path)

    def list_documents(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def search_and_rerank(
        self,
        query: str,
        top_k: int = 3,
        source_filter: str = "All Documents",
        min_score: float = 0.28,
    ) -> list[RetrievedChunk]:
        if self.index.ntotal == 0 or not self.chunks:
            return []

        query_vec = self.embed_texts([query])
        candidate_k = min(self.index.ntotal, max(top_k * 4, 12))
        scores, indices = self.index.search(query_vec, candidate_k)

        query_terms = {w.lower() for w in query.split() if len(w) > 3}
        candidates: list[RetrievedChunk] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[idx]
            if source_filter != "All Documents" and chunk.source != source_filter:
                continue

            vec_score = float(score)
            if vec_score < min_score:
                continue

            chunk_lower = chunk.text.lower()
            term_hits = sum(1 for t in query_terms if t in chunk_lower)
            lexical_bonus = (term_hits / len(query_terms)) * 0.15 if query_terms else 0.0
            rerank_score = round(min(1.0, vec_score + lexical_bonus), 4)

            candidates.append(
                RetrievedChunk(
                    **chunk.model_dump(),
                    vector_score=round(vec_score, 4),
                    rerank_score=rerank_score,
                )
            )

        candidates.sort(key=lambda x: x.rerank_score, reverse=True)
        return candidates[:top_k]

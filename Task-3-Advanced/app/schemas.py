from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    source: str
    file_type: str
    page_or_section: str
    text: str


class RetrievedChunk(DocumentChunk):
    vector_score: float = Field(..., description="Cosine similarity score from FAISS")
    rerank_score: float = Field(..., description="Combined semantic + keyword overlap score")


class IngestResponse(BaseModel):
    status: str
    files_processed: list[str]
    chunks_added: int
    total_indexed_chunks: int
    suggested_questions: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    source_filter: str = Field(default="All Documents")
    top_k: int = Field(default=3, ge=1, le=8)
    use_query_rewrite: bool = Field(default=True)


class QueryResponse(BaseModel):
    original_question: str
    rewritten_question: str
    answer: str
    confidence_level: str
    groundedness_verified: bool
    grounding_notes: str
    latency_seconds: float
    retrieved_chunks: list[RetrievedChunk]


class IndexStatsResponse(BaseModel):
    total_chunks: int
    indexed_documents: list[str]

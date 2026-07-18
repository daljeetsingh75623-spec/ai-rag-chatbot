from typing import List, Optional

from pydantic import BaseModel


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    conversation_id: Optional[str] = None


class CitationModel(BaseModel):
    citation_id: str
    source: str
    page: int
    snippet: str
    relevance_score: float


class SourceChunk(BaseModel):
    text: str
    source: str
    page: int
    relevance_score: float


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    citations: List[CitationModel]
    unique_sources: List[str]
    question: str
    num_chunks_used: int
    conversation_id: str = ""


class UploadResponse(BaseModel):
    message: str
    filename: str
    num_pages: int
    num_chunks: int


class HealthResponse(BaseModel):
    status: str
    model: str
    embedding_model: str
    index_size: int
    embedding_cache: dict = {}



class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

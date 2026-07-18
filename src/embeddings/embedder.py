from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from config import settings


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Get the HuggingFace embedding model.

    Returns:
        Configured HuggingFaceEmbeddings instance.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class EmbeddingService:
    """Service for generating embeddings from text."""

    def __init__(self):
        self.embeddings = get_embeddings()

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string."""
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple document texts."""
        return self.embeddings.embed_documents(texts)

    @property
    def dimension(self) -> int:
        return settings.embedding_dimension


embedding_service = EmbeddingService()

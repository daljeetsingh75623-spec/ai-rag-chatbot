from dataclasses import dataclass
from typing import List

from config import settings
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import vector_store


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store with relevance metadata."""

    text: str
    score: float
    source: str
    page: int
    chunk_index: int


class Retriever:
    """Retrieves relevant document chunks for a given query."""

    def __init__(self):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int | None = None) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User query string.
            top_k: Number of chunks to retrieve.

        Returns:
            List of RetrievedChunk objects sorted by relevance.
        """
        top_k = top_k or settings.top_k

        if self.vector_store.index is None or self.vector_store.size == 0:
            return []

        query_embedding = self.embedding_service.embed_query(query)
        results = self.vector_store.search(query_embedding, top_k)

        retrieved = []
        for doc, score in results:
            chunk = RetrievedChunk(
                text=doc.page_content,
                score=score,
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page", 0),
                chunk_index=doc.metadata.get("chunk_index", 0),
            )
            retrieved.append(chunk)

        return retrieved

    def retrieve_context(self, query: str, top_k: int | None = None) -> str:
        """
        Retrieve and format chunks as a context string for the LLM.

        Args:
            query: User query string.
            top_k: Number of chunks to retrieve.

        Returns:
            Formatted context string with source attribution.
        """
        chunks = self.retrieve(query, top_k)

        if not chunks:
            return "No relevant context found."

        context_parts = []
        for chunk in chunks:
            context_parts.append(
                f"[Source: {chunk.source}, Page {chunk.page}] "
                f"(Relevance: {chunk.score:.2f})\n{chunk.text}"
            )

        return "\n\n---\n\n".join(context_parts)


retriever = Retriever()

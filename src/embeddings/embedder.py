import hashlib
from typing import List

from langchain_huggingface import HuggingFaceEmbeddings

from config import settings
from src.embeddings.cache import embedding_cache
from src.errors.logging import get_logger

logger = get_logger("embeddings")


class EmbeddingService:
    """Service for generating embeddings with caching and batch processing."""

    BATCH_SIZE = 64

    def __init__(self):
        self._model = None

    @property
    def _embeddings(self) -> HuggingFaceEmbeddings:
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {settings.embedding_model_name}")
            self._model = HuggingFaceEmbeddings(
                model_name=settings.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            logger.info("Embedding model loaded")
        return self._model

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query string (cached)."""
        cached = embedding_cache.get(text)
        if cached is not None:
            return cached
        embedding = self._embeddings.embed_query(text)
        embedding_cache.put(text, embedding)
        return embedding

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts in batches with per-text caching."""
        results: List[List[float]] = [None] * len(texts)
        uncached_indices = []
        uncached_texts = []

        for i, text in enumerate(texts):
            cached = embedding_cache.get(text)
            if cached is not None:
                results[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if not uncached_texts:
            logger.info(f"Cache hit: all {len(texts)} texts cached")
            return results

        logger.info(
            f"Embedding {len(uncached_texts)}/{len(texts)} texts "
            f"({len(texts) - len(uncached_texts)} from cache)"
        )

        for batch_start in range(0, len(uncached_texts), self.BATCH_SIZE):
            batch_end = batch_start + self.BATCH_SIZE
            batch_texts = uncached_texts[batch_start:batch_end]
            batch_embeddings = self._embeddings.embed_documents(batch_texts)

            for j, embedding in enumerate(batch_embeddings):
                idx = uncached_indices[batch_start + j]
                results[idx] = embedding
                embedding_cache.put(uncached_texts[batch_start + j], embedding)

        return results

    @property
    def dimension(self) -> int:
        return settings.embedding_dimension

    def clear_cache(self) -> None:
        embedding_cache.clear()


embedding_service = EmbeddingService()

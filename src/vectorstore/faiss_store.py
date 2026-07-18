import os
import pickle
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np
from langchain_core.documents import Document

from config import settings


class FAISSVectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, dimension: int | None = None):
        self.dimension = dimension or settings.embedding_dimension
        self.index: faiss.Index | None = None
        self.chunks: List[Document] = []

    def create_index(
        self, chunks: List[Document], embeddings: List[List[float]]
    ) -> faiss.Index:
        """Create a FAISS index from chunks and their embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) count mismatch"
            )
        if len(chunks) == 0:
            raise ValueError("Cannot create index from empty data")

        vectors = np.array(embeddings, dtype=np.float32)

        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)
        self.chunks = chunks

        return self.index

    def save_index(self, index_path: str | Path | None = None) -> Path:
        """Save FAISS index and chunks to disk."""
        if self.index is None:
            raise RuntimeError("No index to save. Call create_index first.")

        index_path = Path(index_path or settings.faiss_index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(index_path) + ".faiss")

        with open(str(index_path) + ".chunks", "wb") as f:
            pickle.dump(self.chunks, f)

        return index_path

    def load_index(self, index_path: str | Path | None = None) -> bool:
        """Load FAISS index and chunks from disk. Returns True if successful."""
        index_path = Path(index_path or settings.faiss_index_path)
        faiss_path = str(index_path) + ".faiss"
        chunks_path = str(index_path) + ".chunks"

        if not os.path.exists(faiss_path) or not os.path.exists(chunks_path):
            return False

        self.index = faiss.read_index(faiss_path)

        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)

        return True

    def search(
        self, query_embedding: List[float], top_k: int | None = None
    ) -> List[Tuple[Document, float]]:
        """Search for similar chunks. Returns list of (Document, score)."""
        if self.index is None:
            raise RuntimeError("No index loaded. Call create_index or load_index first.")

        top_k = top_k or settings.top_k
        top_k = min(top_k, self.index.ntotal)

        query_vector = np.array([query_embedding], dtype=np.float32)
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[idx], float(dist)))

        return results

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        return self.index.ntotal if self.index else 0


vector_store = FAISSVectorStore()

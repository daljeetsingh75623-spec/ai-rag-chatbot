import os
import pytest
from langchain_core.documents import Document

from src.vectorstore.faiss_store import FAISSVectorStore


@pytest.fixture
def sample_chunks():
    return [
        Document(page_content="Revenue was $5M in Q3 2024", metadata={"source": "a.pdf", "page": 1, "chunk_index": 0}),
        Document(page_content="Employees grew to 620 in 2024", metadata={"source": "a.pdf", "page": 2, "chunk_index": 1}),
    ]


@pytest.fixture
def sample_embeddings():
    return [[0.1] * 384, [0.2] * 384]


@pytest.fixture
def populated_store(sample_chunks, sample_embeddings):
    store = FAISSVectorStore()
    store.create_index(sample_chunks, sample_embeddings)
    return store


class TestCreateIndex:
    def test_creates_index(self, populated_store):
        assert populated_store.size == 2

    def test_chunks_stored(self, populated_store):
        assert len(populated_store.chunks) == 2

    def test_empty_data_raises(self):
        store = FAISSVectorStore()
        with pytest.raises(ValueError, match="empty"):
            store.create_index([], [])

    def test_mismatched_lengths_raises(self):
        store = FAISSVectorStore()
        docs = [Document(page_content="a", metadata={})]
        with pytest.raises(ValueError, match="mismatch"):
            store.create_index(docs, [[0.1] * 384, [0.2] * 384])


class TestSearch:
    def test_returns_results(self, populated_store):
        results = populated_store.search([0.1] * 384, top_k=2)
        assert len(results) == 2

    def test_results_are_document_score_tuples(self, populated_store):
        results = populated_store.search([0.1] * 384, top_k=1)
        doc, score = results[0]
        assert isinstance(doc, Document)
        assert isinstance(score, float)

    def test_top_k_limits_results(self, populated_store):
        results = populated_store.search([0.1] * 384, top_k=1)
        assert len(results) == 1

    def test_no_index_raises(self):
        store = FAISSVectorStore()
        with pytest.raises(RuntimeError):
            store.search([0.1] * 384)


class TestSaveLoad:
    def test_roundtrip(self, populated_store, tmp_path):
        path = tmp_path / "test_index"
        populated_store.save_index(path)

        loaded = FAISSVectorStore()
        assert loaded.load_index(path) is True
        assert loaded.size == populated_store.size
        assert len(loaded.chunks) == len(populated_store.chunks)

    def test_load_nonexistent(self):
        store = FAISSVectorStore()
        assert store.load_index("nonexistent/path") is False

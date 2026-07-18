import pytest
from langchain_core.documents import Document

from src.retrieval.retriever import Retriever, RetrievedChunk
from src.vectorstore.faiss_store import FAISSVectorStore
from src.embeddings.embedder import embedding_service


@pytest.fixture(scope="module")
def retriever():
    docs = [
        Document(page_content="TechCorp reported revenue of $45.2 million in 2024.", metadata={"source": "report.pdf", "page": 1, "total_pages": 2, "chunk_index": 0}),
        Document(page_content="The company grew to 620 employees in 2024.", metadata={"source": "report.pdf", "page": 2, "total_pages": 2, "chunk_index": 1}),
    ]
    texts = [d.page_content for d in docs]
    embeddings = embedding_service.embed_documents(texts)

    store = FAISSVectorStore()
    store.create_index(docs, embeddings)

    ret = Retriever()
    ret.vector_store = store
    return ret


class TestRetrieve:
    def test_returns_retrieved_chunks(self, retriever):
        results = retriever.retrieve("revenue")
        assert len(results) > 0
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_chunk_has_all_fields(self, retriever):
        results = retriever.retrieve("employees")
        chunk = results[0]
        assert chunk.text
        assert chunk.source
        assert chunk.page > 0
        assert isinstance(chunk.score, float)

    def test_top_k_limits(self, retriever):
        results = retriever.retrieve("revenue", top_k=1)
        assert len(results) == 1

    def test_empty_index_returns_empty(self):
        store = FAISSVectorStore()
        ret = Retriever()
        ret.vector_store = store
        results = ret.retrieve("anything")
        assert results == []


class TestRetrieveContext:
    def test_returns_formatted_string(self, retriever):
        context = retriever.retrieve_context("revenue")
        assert "[Source:" in context
        assert "Relevance:" in context

    def test_empty_returns_message(self):
        store = FAISSVectorStore()
        ret = Retriever()
        ret.vector_store = store
        context = ret.retrieve_context("anything")
        assert context == "No relevant context found."

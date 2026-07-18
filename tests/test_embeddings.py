import numpy as np
import pytest

from src.embeddings.embedder import EmbeddingService


@pytest.fixture(scope="module")
def service():
    return EmbeddingService()


class TestEmbedQuery:
    def test_returns_list_of_floats(self, service):
        vec = service.embed_query("hello world")
        assert isinstance(vec, list)
        assert all(isinstance(x, float) for x in vec)

    def test_correct_dimension(self, service):
        vec = service.embed_query("test")
        assert len(vec) == 384

    def test_unit_normalized(self, service):
        vec = np.array(service.embed_query("test"))
        assert abs(np.linalg.norm(vec) - 1.0) < 1e-5


class TestEmbedDocuments:
    def test_batch_embedding(self, service):
        texts = ["hello", "world", "test"]
        vectors = service.embed_documents(texts)
        assert len(vectors) == 3
        assert all(len(v) == 384 for v in vectors)

    def test_empty_list(self, service):
        vectors = service.embed_documents([])
        assert vectors == []


class TestSemanticSimilarity:
    def test_related_texts_more_similar(self, service):
        v1 = np.array(service.embed_query("revenue growth"))
        v2 = np.array(service.embed_query("income increased"))
        v3 = np.array(service.embed_query("the cat sat on the mat"))

        sim_related = float(np.dot(v1, v2))
        sim_unrelated = float(np.dot(v1, v3))

        assert sim_related > sim_unrelated

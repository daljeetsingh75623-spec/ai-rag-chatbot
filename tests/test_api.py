import pytest
from fastapi.testclient import TestClient
from main import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_has_status(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"

    def test_health_has_model(self, client):
        data = client.get("/health").json()
        assert "model" in data


class TestUpload:
    def test_upload_pdf(self, client):
        with open("data/sample_report.pdf", "rb") as f:
            r = client.post("/upload", files={"file": ("test.pdf", f, "application/pdf")})
        assert r.status_code == 200
        data = r.json()
        assert data["num_pages"] > 0
        assert data["num_chunks"] > 0

    def test_upload_non_pdf_rejected(self, client):
        r = client.post("/upload", files={"file": ("test.txt", b"hello", "text/plain")})
        assert r.status_code == 400


class TestAsk:
    def test_ask_returns_answer(self, client):
        r = client.post("/ask", json={"question": "What was the revenue?"})
        assert r.status_code == 200
        data = r.json()
        assert len(data["answer"]) > 0

    def test_ask_has_sources(self, client):
        r = client.post("/ask", json={"question": "revenue"})
        data = r.json()
        assert len(data["sources"]) > 0

    def test_ask_has_metadata(self, client):
        r = client.post("/ask", json={"question": "revenue"})
        data = r.json()
        assert "question" in data
        assert "num_chunks_used" in data

"""Test for FastAPI endpoints using TestClient (no server needed)."""
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

# Test 1: Health check
print("=" * 60)
print("TEST 1: GET /health")
print("=" * 60)

r = client.get("/health")
print(f"  Status: {r.status_code}")
data = r.json()
print(f"  Body: {data}")
assert r.status_code == 200
assert data["status"] == "healthy"
print("  PASS")
print()

# Test 2: Upload PDF
print("=" * 60)
print("TEST 2: POST /upload")
print("=" * 60)

with open("data/sample_report.pdf", "rb") as f:
    r = client.post("/upload", files={"file": ("sample_report.pdf", f, "application/pdf")})
print(f"  Status: {r.status_code}")
data = r.json()
print(f"  Body: {data}")
assert r.status_code == 200
assert data["num_pages"] == 2
assert data["num_chunks"] >= 1
print("  PASS")
print()

# Test 3: Ask question
print("=" * 60)
print("TEST 3: POST /ask")
print("=" * 60)

r = client.post("/ask", json={"question": "What was the revenue?"})
print(f"  Status: {r.status_code}")
data = r.json()
print(f"  Answer: {data['answer']}")
print(f"  Chunks used: {data['num_chunks_used']}")
print(f"  Sources: {len(data['sources'])}")
assert r.status_code == 200
assert len(data["answer"]) > 0
assert len(data["sources"]) > 0
print("  PASS")
print()

# Test 4: Upload non-PDF returns 400
print("=" * 60)
print("TEST 4: Upload non-PDF returns 400")
print("=" * 60)

r = client.post("/upload", files={"file": ("test.txt", b"hello", "text/plain")})
print(f"  Status: {r.status_code}")
assert r.status_code == 400
print("  PASS")
print()

# Test 5: Health reflects index size
print("=" * 60)
print("TEST 5: Health shows index size > 0")
print("=" * 60)

r = client.get("/health")
data = r.json()
print(f"  Index size: {data['index_size']}")
assert data["index_size"] >= 1
print("  PASS")
print()

# Test 6: Swagger docs
print("=" * 60)
print("TEST 6: Swagger docs at /docs")
print("=" * 60)

r = client.get("/docs")
print(f"  Status: {r.status_code}")
assert r.status_code == 200
print("  PASS")
print()

print("ALL TESTS PASSED!")

"""Test for error handling."""
from fastapi.testclient import TestClient
from main import app
from src.errors.exceptions import (
    RAGException,
    PDFProcessingError,
    EmbeddingError,
    VectorStoreError,
    LLMServiceError,
    NoDocumentsError,
    InvalidInputError,
)

client = TestClient(app)

# --- Exception class tests ---
print("=" * 60)
print("EXCEPTION CLASSES")
print("=" * 60)

print("\nTEST 1: RAGException hierarchy")
assert issubclass(PDFProcessingError, RAGException)
assert issubclass(EmbeddingError, RAGException)
assert issubclass(VectorStoreError, RAGException)
assert issubclass(LLMServiceError, RAGException)
assert issubclass(NoDocumentsError, RAGException)
assert issubclass(InvalidInputError, RAGException)
print("  All inherit from RAGException")
print("  PASS")

print("\nTEST 2: Exception messages")
e = PDFProcessingError("test.pdf", "corrupted")
assert "test.pdf" in str(e)
assert "corrupted" in str(e)
e = LLMServiceError("timeout")
assert "timeout" in str(e)
e = NoDocumentsError()
assert "No documents" in str(e)
print("  Messages contain context")
print("  PASS")

print("\nTEST 3: Exception has message attribute")
e = RAGException("test error")
assert e.message == "test error"
print("  PASS")

# --- API Error Handling ---
print("\n" + "=" * 60)
print("API ERROR HANDLING")
print("=" * 60)

print("\nTEST 4: Empty question returns 400")
r = client.post("/ask", json={"question": ""})
print(f"  Status: {r.status_code}")
assert r.status_code == 400
print("  PASS")

print("\nTEST 5: Whitespace-only question returns 400")
r = client.post("/ask", json={"question": "   "})
print(f"  Status: {r.status_code}")
assert r.status_code == 400
print("  PASS")

print("\nTEST 6: Upload non-PDF returns 400")
r = client.post("/upload", files={"file": ("test.txt", b"hello", "text/plain")})
print(f"  Status: {r.status_code}")
assert r.status_code == 400
print("  PASS")

print("\nTEST 7: History for nonexistent conversation returns 404")
r = client.get("/history/nonexistent-id")
print(f"  Status: {r.status_code}")
assert r.status_code == 404
print("  PASS")

print("\nTEST 8: Health still works after errors")
r = client.get("/health")
assert r.status_code == 200
print("  Status: 200")
print("  PASS")

# --- Upload and then test more errors ---
print("\nTEST 9: Upload valid PDF")
with open("data/sample_report.pdf", "rb") as f:
    r = client.post("/upload", files={"file": ("sample.pdf", f, "application/pdf")})
assert r.status_code == 200
print("  Uploaded successfully")
print("  PASS")

print("\nTEST 10: Ask works with valid data")
r = client.post("/ask", json={"question": "What was the revenue?"})
assert r.status_code == 200
print(f"  Status: {r.status_code}")
print("  PASS")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)

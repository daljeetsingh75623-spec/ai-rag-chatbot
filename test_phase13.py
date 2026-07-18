"""Test for source citations - unit + integration."""
from src.retrieval.retriever import RetrievedChunk
from src.citations.citations import Citation, CitationResult

# --- Unit Tests ---
print("=" * 60)
print("UNIT TESTS: Citations")
print("=" * 60)

chunks = [
    RetrievedChunk(text="Revenue was $45.2M in 2024.", score=0.95, source="report.pdf", page=1, chunk_index=0),
    RetrievedChunk(text="Employees grew to 620.", score=0.87, source="report.pdf", page=2, chunk_index=1),
    RetrievedChunk(text="Expansion to Europe planned.", score=0.72, source="strategy.pdf", page=1, chunk_index=2),
]

# Test 1: from_chunks creates citations
print("\nTEST 1: CitationResult.from_chunks")
result = CitationResult.from_chunks(chunks)
assert len(result.citations) == 3
assert all(isinstance(c, Citation) for c in result.citations)
print(f"  Citations: {len(result.citations)}")
for c in result.citations:
    print(f"    {c.citation_id} {c.source}, Page {c.page} (score: {c.relevance_score})")
print("  PASS")

# Test 2: Citation IDs are numbered
print("\nTEST 2: Citation IDs are sequential")
ids = [c.citation_id for c in result.citations]
assert ids == ["[1]", "[2]", "[3]"]
print(f"  IDs: {ids}")
print("  PASS")

# Test 3: format_for_answer
print("\nTEST 3: format_for_answer")
formatted = result.format_for_answer()
assert "Sources:" in formatted
assert "[1]" in formatted
assert "report.pdf" in formatted
print(formatted)
print("  PASS")

# Test 4: format_for_api
print("\nTEST 4: format_for_api")
api_data = result.format_for_api()
assert len(api_data) == 3
assert "citation_id" in api_data[0]
assert "snippet" in api_data[0]
print(f"  API fields: {list(api_data[0].keys())}")
print("  PASS")

# Test 5: unique_sources
print("\nTEST 5: unique_sources")
sources = result.unique_sources
assert "report.pdf" in sources
assert "strategy.pdf" in sources
assert len(sources) == 2
print(f"  Unique sources: {sources}")
print("  PASS")

# Test 6: filter_by_source
print("\nTEST 6: filter_by_source")
report_citations = result.filter_by_source("report.pdf")
assert len(report_citations) == 2
assert all(c.source == "report.pdf" for c in report_citations)
print(f"  report.pdf citations: {len(report_citations)}")
print("  PASS")

# Test 7: Empty citations
print("\nTEST 7: Empty CitationResult")
empty = CitationResult()
assert empty.format_for_answer() == ""
assert empty.unique_sources == []
assert empty.format_for_api() == []
print("  Handles empty gracefully")
print("  PASS")

# --- Integration: API Response ---
print("\n" + "=" * 60)
print("INTEGRATION: API response with citations")
print("=" * 60)

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

# Upload first
with open("data/sample_report.pdf", "rb") as f:
    client.post("/upload", files={"file": ("sample.pdf", f, "application/pdf")})

# Ask with citations
print("\nTEST 8: POST /ask returns citations")
r = client.post("/ask", json={"question": "What was the revenue?"})
assert r.status_code == 200
data = r.json()

assert "citations" in data
assert "unique_sources" in data
assert len(data["citations"]) > 0
assert len(data["unique_sources"]) > 0

print(f"  Answer: {data['answer'][:80]}...")
print(f"  Citations: {len(data['citations'])}")
for c in data["citations"]:
    print(f"    {c['citation_id']} {c['source']}, Page {c['page']}")
print(f"  Unique sources: {data['unique_sources']}")
print("  PASS")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)

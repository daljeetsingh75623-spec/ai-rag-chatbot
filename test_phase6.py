"""Test for retriever - full pipeline."""
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever, RetrievedChunk

# Build the index first
docs = load_pdf("data/sample_report.pdf")
chunks = chunk_documents(docs)
texts = [c.page_content for c in chunks]
embeddings = embedding_service.embed_documents(texts)

store = FAISSVectorStore()
store.create_index(chunks, embeddings)

# Create retriever with our store
ret = Retriever()
ret.vector_store = store

# Test 1: retrieve() returns RetrievedChunk objects
print("=" * 60)
print("TEST 1: retrieve() returns structured results")
print("=" * 60)

results = ret.retrieve("What was the revenue?")
print(f"  Query: 'What was the revenue?'")
print(f"  Results: {len(results)}")
for r in results:
    print(f"    score={r.score:.4f} | source={r.source} | page={r.page} | chunk_index={r.chunk_index}")
    assert isinstance(r, RetrievedChunk)
    assert r.text
    assert r.source
    assert r.page > 0
print("  PASS")
print()

# Test 2: retrieve_context() returns formatted string
print("=" * 60)
print("TEST 2: retrieve_context() returns formatted context")
print("=" * 60)

context = ret.retrieve_context("What was the revenue?")
print(context[:300])
print("...")
assert "[Source:" in context
assert "Relevance:" in context
assert "---" in context
print("  PASS")
print()

# Test 3: Different queries return different scores
print("=" * 60)
print("TEST 3: Different queries produce different score distributions")
print("=" * 60)

r_revenue = ret.retrieve("revenue growth")
r_employees = ret.retrieve("employee headcount")

scores_rev = [r.score for r in r_revenue]
scores_emp = [r.score for r in r_employees]
print(f"  'revenue growth' scores:     {[f'{s:.4f}' for s in scores_rev]}")
print(f"  'employee headcount' scores: {[f'{s:.4f}' for s in scores_emp]}")

# The score distributions should differ between queries
assert scores_rev != scores_emp, "Different queries should produce different scores"
print("  Score distributions differ - PASS")
print()

# Test 4: Custom top_k
print("=" * 60)
print("TEST 4: Custom top_k=1 returns single result")
print("=" * 60)

results_k1 = ret.retrieve("company overview", top_k=1)
assert len(results_k1) == 1
print(f"  top_k=1 -> {len(results_k1)} result")
print("  PASS")
print()

# Test 5: Empty context when no index
print("=" * 60)
print("TEST 5: Empty context when no docs indexed")
print("=" * 60)

empty_store = FAISSVectorStore()
empty_ret = Retriever()
empty_ret.vector_store = empty_store
context = empty_ret.retrieve_context("anything")
assert context == "No relevant context found."
print("  Correctly returns empty message")
print("  PASS")
print()

print("ALL TESTS PASSED!")

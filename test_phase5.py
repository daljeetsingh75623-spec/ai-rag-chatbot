"""Test for FAISS vector store - end-to-end."""
from langchain_core.documents import Document
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import FAISSVectorStore

# Test 1: Create index from chunks
print("=" * 60)
print("TEST 1: Create index from PDF -> chunks -> embeddings")
print("=" * 60)

docs = load_pdf("data/sample_report.pdf")
chunks = chunk_documents(docs)
texts = [c.page_content for c in chunks]
embeddings = embedding_service.embed_documents(texts)

store = FAISSVectorStore()
store.create_index(chunks, embeddings)
print(f"  Index created: {store.size} vectors")
assert store.size == len(chunks)
print("  PASS")
print()

# Test 2: Search
print("=" * 60)
print("TEST 2: Similarity search")
print("=" * 60)

query = "What was the revenue?"
query_vec = embedding_service.embed_query(query)
results = store.search(query_vec, top_k=2)

print(f"  Query: '{query}'")
print(f"  Results: {len(results)}")
for doc, score in results:
    preview = doc.page_content[:80].replace("\n", " ")
    print(f"    Score={score:.4f} | page={doc.metadata['page']} | {preview}...")
assert len(results) > 0
assert results[0][1] > 0  # Score should be positive
print("  PASS")
print()

# Test 3: Save and load index
print("=" * 60)
print("TEST 3: Save and load index from disk")
print("=" * 60)

save_path = "indexes/test_phase5"
store.save_index(save_path)
print(f"  Saved to {save_path}.faiss + {save_path}.chunks")

store2 = FAISSVectorStore()
loaded = store2.load_index(save_path)
assert loaded is True
assert store2.size == store.size
print(f"  Loaded: {store2.size} vectors")
print("  PASS")
print()

# Test 4: Search on loaded index matches original
print("=" * 60)
print("TEST 4: Loaded index returns same results")
print("=" * 60)

results2 = store2.search(query_vec, top_k=2)
for r1, r2 in zip(results, results2):
    assert r1[0].page_content == r2[0].page_content
    assert abs(r1[1] - r2[1]) < 1e-5
print("  Results match perfectly")
print("  PASS")
print()

# Test 5: Load non-existent index
print("=" * 60)
print("TEST 5: Load non-existent index returns False")
print("=" * 60)

store3 = FAISSVectorStore()
loaded = store3.load_index("indexes/nonexistent")
assert loaded is False
print("  Correctly returned False")
print("  PASS")
print()

# Test 6: Search on empty store raises error
print("=" * 60)
print("TEST 6: Search without index raises RuntimeError")
print("=" * 60)

store4 = FAISSVectorStore()
try:
    store4.search(query_vec)
    print("  ERROR: Should have raised")
except RuntimeError as e:
    print(f"  Correctly raised: {e}")
    print("  PASS")
print()

# Cleanup
import os
for suffix in [".faiss", ".chunks"]:
    path = f"{save_path}{suffix}"
    if os.path.exists(path):
        os.remove(path)

print("ALL TESTS PASSED!")

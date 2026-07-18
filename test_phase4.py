"""Test for embeddings module."""
import time
from src.embeddings.embedder import EmbeddingService

svc = EmbeddingService()

# Test 1: Model loads and correct dimension
print("=" * 60)
print("TEST 1: Embedding dimension = 384")
print("=" * 60)
vec = svc.embed_query("hello world")
print(f"  Dimension: {len(vec)}")
assert len(vec) == 384, f"Expected 384, got {len(vec)}"
print("  PASS")
print()

# Test 2: Batch embedding
print("=" * 60)
print("TEST 2: Batch embed_documents")
print("=" * 60)
texts = [
    "The company revenue grew 15 percent",
    "Employees enjoy flexible work arrangements",
    "The stock market experienced high volatility",
]
vectors = svc.embed_documents(texts)
print(f"  Embedded {len(vectors)} texts")
assert len(vectors) == 3
for i, v in enumerate(vectors):
    assert len(v) == 384
print("  PASS")
print()

# Test 3: Similarity — related texts should be closer
print("=" * 60)
print("TEST 3: Semantic similarity")
print("=" * 60)
import numpy as np

v1 = np.array(svc.embed_query("revenue growth rate"))
v2 = np.array(svc.embed_query("income increased significantly"))
v3 = np.array(svc.embed_query("the cat sat on the mat"))

sim_related = float(np.dot(v1, v2))
sim_unrelated = float(np.dot(v1, v3))

print(f"  'revenue growth' vs 'income increased': {sim_related:.4f}")
print(f"  'revenue growth' vs 'cat sat on mat':   {sim_unrelated:.4f}")
assert sim_related > sim_unrelated, "Related texts should be more similar"
print("  Related > Unrelated — PASS")
print()

# Test 4: Normalized vectors
print("=" * 60)
print("TEST 4: Vectors are unit-normalized")
print("=" * 60)
norm = np.linalg.norm(vec)
print(f"  Vector norm: {norm:.6f}")
assert abs(norm - 1.0) < 1e-5, f"Expected ~1.0, got {norm}"
print("  PASS")
print()

# Test 5: Speed benchmark
print("=" * 60)
print("TEST 5: Embedding speed (100 texts)")
print("=" * 60)
sample_texts = ["This is a test sentence about technology."] * 100
start = time.time()
svc.embed_documents(sample_texts)
elapsed = time.time() - start
print(f"  100 texts in {elapsed:.2f}s ({100/elapsed:.0f} texts/sec)")
print("  PASS")
print()

print("ALL TESTS PASSED!")

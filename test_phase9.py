"""Test for RAG chain - full end-to-end pipeline."""
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever
from src.chain.rag_chain import RAGChain

# Build the index
docs = load_pdf("data/sample_report.pdf")
chunks = chunk_documents(docs)
texts = [c.page_content for c in chunks]
embeddings = embedding_service.embed_documents(texts)

store = FAISSVectorStore()
store.create_index(chunks, embeddings)

# Wire up retriever and chain
ret = Retriever()
ret.vector_store = store

chain = RAGChain()
chain.retriever = ret

# Test 1: Full pipeline - revenue question
print("=" * 60)
print("TEST 1: What was the revenue?")
print("=" * 60)

response = chain.invoke("What was the revenue?")
print(f"  Answer: {response.answer}")
print(f"  Chunks used: {response.num_chunks_used}")
print(f"  Sources:")
for s in response.sources:
    print(f"    [{s['source']}, Page {s['page']}] score={s['relevance_score']}")

assert len(response.answer) > 0
assert response.num_chunks_used > 0
assert len(response.sources) > 0
print("  PASS")
print()

# Test 2: Employee question
print("=" * 60)
print("TEST 2: How many employees does TechCorp have?")
print("=" * 60)

response = chain.invoke("How many employees does TechCorp have?")
print(f"  Answer: {response.answer}")
print(f"  Chunks used: {response.num_chunks_used}")
print("  PASS")
print()

# Test 3: Out-of-scope question
print("=" * 60)
print("TEST 3: Out-of-scope question")
print("=" * 60)

response = chain.invoke("What is the meaning of life?")
print(f"  Answer: {response.answer}")
assert len(response.answer) > 0
print("  PASS")
print()

# Test 4: Response structure
print("=" * 60)
print("TEST 4: RAGResponse structure validation")
print("=" * 60)

assert hasattr(response, "answer")
assert hasattr(response, "sources")
assert hasattr(response, "question")
assert hasattr(response, "num_chunks_used")
assert response.question == "What is the meaning of life?"
print("  All fields present and correct")
print("  PASS")
print()

print("ALL TESTS PASSED!")

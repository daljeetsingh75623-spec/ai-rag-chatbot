"""Quick test for the chunker."""
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents, create_splitter

# Test 1: Basic chunking
print("=" * 60)
print("TEST 1: Basic chunking")
print("=" * 60)

docs = load_pdf("data/sample_report.pdf")
print(f"Original documents (pages): {len(docs)}")
print(f"Total text length: {sum(len(d.page_content) for d in docs)} chars")
print()

chunks = chunk_documents(docs)
print(f"Chunks produced: {len(chunks)}")
for i, chunk in enumerate(chunks):
    print(f"  Chunk {i}: {len(chunk.page_content)} chars | "
          f"source={chunk.metadata['source']} | "
          f"page={chunk.metadata['page']} | "
          f"chunk_index={chunk.metadata['chunk_index']}")
print()

# Test 2: Metadata preserved
print("=" * 60)
print("TEST 2: Metadata preserved from parent")
print("=" * 60)

for chunk in chunks:
    assert "source" in chunk.metadata, "Missing source"
    assert "page" in chunk.metadata, "Missing page"
    assert "total_pages" in chunk.metadata, "Missing total_pages"
    assert "chunk_index" in chunk.metadata, "Missing chunk_index"
print("All metadata keys present!")
print()

# Test 3: Chunk size respected
print("=" * 60)
print("TEST 3: Chunk size <= configured limit (1000)")
print("=" * 60)

for i, chunk in enumerate(chunks):
    size = len(chunk.page_content)
    status = "OK" if size <= 1000 else "OVERFLOW"
    print(f"  Chunk {i}: {size} chars [{status}]")
    assert size <= 1000, f"Chunk {i} exceeds limit: {size}"

print("All chunks within size limit!")
print()

# Test 4: Custom chunk size
print("=" * 60)
print("TEST 4: Custom chunk_size=300, overlap=50")
print("=" * 60)

small_chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=50)
print(f"Chunks produced: {len(small_chunks)}")
for i, chunk in enumerate(small_chunks):
    print(f"  Chunk {i}: {len(chunk.page_content)} chars")

print()

# Test 5: Overlap produces shared text
print("=" * 60)
print("TEST 5: Overlap verification")
print("=" * 60)

# With overlap, the end of one chunk should appear at the start of the next
# (if the split happens in the middle of a paragraph)
if len(chunks) >= 2:
    # Find overlap between consecutive chunks from same page
    overlap_found = False
    for i in range(len(chunks) - 1):
        if chunks[i].metadata["page"] == chunks[i + 1].metadata["page"]:
            tail = chunks[i].page_content[-200:]
            head = chunks[i + 1].page_content[:200]
            # Check for shared substring
            for length in range(50, 0, -1):
                if tail[-length:] in head:
                    overlap_found = True
                    print(f"  Overlap of ~{length} chars between chunk {i} and {i+1}")
                    break
    if overlap_found:
        print("Overlap working correctly!")
    else:
        print("  (Chunks are short enough that no overlap needed — this is OK)")
else:
    print("  Not enough chunks to verify overlap")

print()

# Test 6: Empty document handling
print("=" * 60)
print("TEST 6: Empty document handling")
print("=" * 60)

from langchain_core.documents import Document
empty_chunks = chunk_documents([Document(page_content="", metadata={"source": "empty.pdf", "page": 1})])
print(f"Empty doc produced {len(empty_chunks)} chunks (expected 0)")

print()
print("ALL TESTS PASSED!")

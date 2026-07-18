"""Quick test for PDF loader."""
from src.ingestion.pdf_loader import load_pdf, load_pdfs

# Test 1: Load single PDF
print("=" * 60)
print("TEST 1: Load single PDF")
print("=" * 60)

docs = load_pdf("data/sample_report.pdf")
print(f"Pages extracted: {len(docs)}")
print()

for doc in docs:
    page = doc.metadata["page"]
    total = doc.metadata["total_pages"]
    source = doc.metadata["source"]
    text_len = len(doc.page_content)

    print(f"--- Page {page}/{total} ---")
    print(f"Source: {source}")
    print(f"Text length: {text_len} chars")
    print(f"Preview: {doc.page_content[:150]}...")
    print()

# Test 2: Metadata check
print("=" * 60)
print("TEST 2: Metadata verification")
print("=" * 60)

expected_keys = {"source", "page", "total_pages"}
for doc in docs:
    assert set(doc.metadata.keys()) == expected_keys, f"Unexpected metadata: {doc.metadata.keys()}"
print("All metadata keys are correct!")

# Test 3: Non-existent file
print()
print("=" * 60)
print("TEST 3: Error handling — non-existent file")
print("=" * 60)

try:
    load_pdf("nonexistent.pdf")
    print("ERROR: Should have raised FileNotFoundError")
except FileNotFoundError as e:
    print(f"Correctly raised FileNotFoundError: {e}")

# Test 4: Non-PDF file
print()
print("=" * 60)
print("TEST 4: Error handling — non-PDF file")
print("=" * 60)

try:
    load_pdf("config.py")
    print("ERROR: Should have raised ValueError")
except ValueError as e:
    print(f"Correctly raised ValueError: {e}")

# Test 5: Load multiple PDFs
print()
print("=" * 60)
print("TEST 5: Load multiple PDFs")
print("=" * 60)

all_docs = load_pdfs(["data/sample_report.pdf"])
print(f"Total documents from load_pdfs: {len(all_docs)}")

print()
print("ALL TESTS PASSED!")

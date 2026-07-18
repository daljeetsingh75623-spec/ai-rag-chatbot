# AI-Powered RAG Document QA System — Master Reference

> Complete project documentation with architecture, code, interview Q&A, and production guidance.

### Progress Tracker

| Phase | Status |
|---|---|
| Phase 1: Environment Setup | COMPLETED |
| Phase 2: PDF Loader & Text Extraction | COMPLETED |
| Phase 3: Chunking | COMPLETED |
| Phase 4: Embeddings | COMPLETED |
| Phase 5: FAISS Vector Store | COMPLETED |
| Phase 6: Retrieval | COMPLETED |
| Phase 7: Prompt Engineering | COMPLETED |
| Phase 8: NVIDIA Llama Integration | COMPLETED |
| Phase 9: RAG Chain | COMPLETED |
| Phase 10: FastAPI | COMPLETED |
| Phase 11: Testing | COMPLETED |
| Phase 12: Conversation Memory | COMPLETED |
| Phase 13: Source Citations | COMPLETED |
| Phase 14: Error Handling | COMPLETED |
| Phase 15: Performance Optimization | PENDING |

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Tech Stack](#3-tech-stack)
4. [Project Structure](#4-project-structure)
5. [Phase 1: Environment Setup](#5-phase-1-environment-setup)
6. [Phase 2: PDF Loader & Text Extraction](#6-phase-2-pdf-loader--text-extraction)
7. [Phase 3: Chunking](#7-phase-3-chunking)
8. [Phase 4: Embeddings](#8-phase-4-embeddings)
9. [Phase 5: FAISS Vector Store](#9-phase-5-faiss-vector-store)
10. [Phase 6: Retrieval](#10-phase-6-retrieval)
11. [Phase 7: Prompt Engineering](#11-phase-7-prompt-engineering)
12. [Phase 8: NVIDIA Llama Integration](#12-phase-8-nvidia-llama-integration)
13. [Phase 9: RAG Chain](#13-phase-9-rag-chain)
14. [Phase 10: FastAPI](#14-phase-10-fastapi)
15. [Phase 11: Testing](#15-phase-11-testing)
16. [Phase 12: Conversation Memory](#16-phase-12-conversation-memory)
17. [Phase 13: Source Citations](#17-phase-13-source-citations)
18. [Phase 14: Error Handling](#18-phase-14-error-handling)
19. [Phase 15: Performance Optimization](#19-phase-15-performance-optimization)
20. [Master Interview Questions](#20-master-interview-questions)
21. [Glossary](#21-glossary)
22. [Configuration Reference](#22-configuration-reference)

---

## 1. Project Overview

### What We're Building

A production-quality **Retrieval-Augmented Generation (RAG)** system that allows users to:

1. Upload PDF documents
2. Ask natural language questions about those documents
3. Get accurate, grounded answers with source citations

### What is RAG?

RAG (Retrieval-Augmented Generation) is a technique that combines:

- **Retrieval**: Finding relevant documents/chunks from a knowledge base
- **Augmented Generation**: Feeding those chunks as context to an LLM so it generates answers grounded in real data

Without RAG, an LLM can only answer from its training data (which has a cutoff date and doesn't include your private documents). RAG bridges this gap.

```
Traditional LLM:
  User Question → LLM → Answer (from training data, may hallucinate)

RAG:
  User Question → Search Knowledge Base → Relevant Chunks → LLM + Chunks → Grounded Answer
```

### Why RAG Over Fine-Tuning?

| Aspect | RAG | Fine-Tuning |
|---|---|---|
| Cost | Low (just embeddings + API calls) | High (GPU hours, training data prep) |
| Updates | Add new docs instantly | Retrain entire model |
| Hallucination | Reduced (grounded in real docs) | Still possible |
| Private Data | Docs stay external | Model memorizes data |
| Setup Time | Hours | Days/Weeks |
| Interpretability | Can cite sources | Black box |

### Key Concepts

- **Document**: A single uploaded file (e.g., a PDF)
- **Chunk**: A piece of a document (split for embedding)
- **Embedding**: A vector (list of numbers) representing the semantic meaning of text
- **Vector Store**: Database that stores embeddings and enables similarity search
- **Similarity Search**: Finding chunks whose embeddings are "close" to the query embedding
- **Context**: The retrieved chunks assembled into a prompt for the LLM
- **Grounded Answer**: LLM response based on provided context, not just training data

---

## 2. Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         CLIENT LAYER                            │
│                                                                 │
│    ┌──────────────┐         ┌──────────────┐                   │
│    │  Web Browser  │         │  API Client   │                   │
│    │  (Frontend)   │         │  (curl/Postman)│                  │
│    └──────┬───────┘         └──────┬───────┘                   │
│           │                         │                           │
└───────────┼─────────────────────────┼───────────────────────────┘
            │         HTTP/JSON       │
            ▼                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                       API LAYER (FastAPI)                        │
│                                                                 │
│    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐   │
│    │  /upload      │    │  /ask         │    │  /health      │   │
│    │  (Ingest PDF) │    │  (Query)      │    │  (Status)     │   │
│    └──────┬───────┘    └──────┬───────┘    └──────────────┘   │
│           │                    │                                 │
└───────────┼────────────────────┼─────────────────────────────────┘
            │                    │
            ▼                    ▼
┌───────────────────┐  ┌──────────────────────────────────────────┐
│  INGESTION PIPELINE │  │            QUERY PIPELINE                │
│                    │  │                                          │
│  ┌──────────────┐  │  │  ┌──────────┐  ┌──────────┐           │
│  │  PDF Loader   │  │  │  │ Embed    │  │ Similarity│           │
│  │  (PyPDF)      │  │  │  │ Question │→ │ Search    │           │
│  └──────┬───────┘  │  │  └──────────┘  │ (FAISS)   │           │
│         │          │  │                └─────┬────┘           │
│         ▼          │  │                      │                  │
│  ┌──────────────┐  │  │                      ▼                  │
│  │  Text         │  │  │  ┌──────────────────────────┐         │
│  │  Splitter     │  │  │  │  Build Context             │         │
│  │  (Recursive)  │  │  │  │  (System + Docs + Question)│         │
│  └──────┬───────┘  │  │  └──────────┬───────────────┘         │
│         │          │  │             │                           │
│         ▼          │  │             ▼                           │
│  ┌──────────────┐  │  │  ┌──────────────────────────┐         │
│  │  Embedder     │  │  │  │  NVIDIA Llama API          │         │
│  │  (HuggingFace)│  │  │  │  (Generate Answer)         │         │
│  └──────┬───────┘  │  │  └──────────┬───────────────┘         │
│         │          │  │             │                           │
│         ▼          │  │             ▼                           │
│  ┌──────────────┐  │  │  ┌──────────────────────────┐         │
│  │  FAISS Index  │  │  │  │  Response + Citations      │         │
│  │  (Store)      │  │  │  └──────────────────────────┘         │
│  └──────────────┘  │  │                                          │
│                    │  └──────────────────────────────────────────┘
└───────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                       STORAGE LAYER                              │
│                                                                 │
│    ┌──────────────────┐        ┌──────────────────────┐        │
│    │  FAISS Index      │        │  File System           │        │
│    │  (Vector DB)      │        │  /data (PDFs)          │        │
│    │                   │        │  /indexes (FAISS)      │        │
│    └──────────────────┘        └──────────────────────┘        │
└─────────────────────────────────────────────────────────────────┘
```

### Data Flow — Ingestion (Upload)

```
PDF File
  │
  ▼
PyPDF extracts raw text per page
  │
  ▼
Raw text (potentially 10,000+ characters)
  │
  ▼
RecursiveCharacterTextSplitter splits into chunks
  │ (chunk_size=1000, chunk_overlap=200)
  ▼
List[Document] — each with page_content + metadata
  │
  ▼
HuggingFace Embedder converts each chunk to a 384-dim vector
  │
  ▼
FAISS index stores all vectors
  │
  ▼
Index saved to disk (indexes/faiss_index)
```

### Data Flow — Query (Ask Question)

```
User Question: "What is the revenue growth rate?"
  │
  ▼
Question embedded to 384-dim vector (same model)
  │
  ▼
FAISS similarity search → Top-K most similar chunks
  │ (top_k=5)
  ▼
5 chunks retrieved with metadata (source, page, etc.)
  │
  ▼
Context assembled:
  System Prompt: "Answer based on the provided context..."
  + Context: Chunk1 + Chunk2 + ... + Chunk5
  + User Question
  │
  ▼
Sent to NVIDIA Llama API
  │
  ▼
LLM generates grounded answer
  │
  ▼
Response + Source Citations returned to user
```

---

## 3. Tech Stack

| Component | Technology | Why |
|---|---|---|
| **Language** | Python 3.12 | Industry standard for AI/ML, best library support |
| **API Framework** | FastAPI | Async support, auto-docs (Swagger), Pydantic validation, high performance |
| **PDF Parsing** | PyPDF | Lightweight, pure Python, no system dependencies |
| **Text Splitting** | LangChain TextSplitter | Battle-tested chunking strategies, clean API |
| **Embeddings** | HuggingFace sentence-transformers | Free, runs locally, no API costs, good quality |
| **Vector Store** | FAISS (CPU) | Facebook's vector similarity library, fast, local, no server needed |
| **LLM** | NVIDIA Llama 3.1 API | Free tier available, powerful open-source model |
| **Orchestration** | LangChain | Standard framework for chaining LLM operations |
| **Config** | Pydantic Settings + dotenv | Type-safe, validated, environment-aware |
| **HTTP Server** | Uvicorn | ASGI server, async, production-grade |

---

## 4. Project Structure

```
ai-rag-chatbot/
│
├── venv/                           # Python virtual environment
├── .env                            # Environment variables (secrets) — gitignored
├── .env.example                    # Template for .env
├── .gitignore                      # Git ignore rules
├── requirements.txt                # Python dependencies
├── config.py                       # Centralized configuration (Pydantic Settings)
├── main.py                         # FastAPI entry point
├── PROJECT_REFERENCE.md            # This document
│
├── src/                            # Application source code
│   ├── __init__.py
│   │
│   ├── ingestion/                  # Phase 2-3: PDF processing
│   │   ├── __init__.py
│   │   ├── pdf_loader.py           # Load PDF, extract text per page
│   │   └── chunker.py              # Split text into overlapping chunks
│   │
│   ├── embeddings/                 # Phase 4: Vector embeddings
│   │   ├── __init__.py
│   │   └── embedder.py             # HuggingFace embedding wrapper
│   │
│   ├── vectorstore/                # Phase 5: Vector storage
│   │   ├── __init__.py
│   │   └── faiss_store.py          # FAISS index CRUD operations
│   │
│   ├── retrieval/                  # Phase 6: Document retrieval
│   │   ├── __init__.py
│   │   └── retriever.py            # Similarity search + metadata filtering
│   │
│   ├── llm/                        # Phase 8: LLM integration
│   │   ├── __init__.py
│   │   └── nvidia_llm.py           # NVIDIA Llama API wrapper
│   │
│   ├── chain/                      # Phase 9: RAG orchestration
│   │   ├── __init__.py
│   │   └── rag_chain.py            # Full RAG pipeline
│   │
│   ├── memory/                     # Phase 12: Conversation history
│   │   ├── __init__.py
│   │   └── conversation.py         # Chat history management
│   │
│   └── api/                        # Phase 10: API layer
│       ├── __init__.py
│       ├── routes.py               # FastAPI endpoints
│       └── schemas.py              # Pydantic request/response models
│
├── tests/                          # Phase 11: Test suite
│   ├── __init__.py
│   ├── test_ingestion.py
│   ├── test_embeddings.py
│   ├── test_vectorstore.py
│   ├── test_retrieval.py
│   ├── test_rag_chain.py
│   └── test_api.py
│
├── data/                           # Uploaded PDF files
└── indexes/                        # Saved FAISS indices
```

### Module Dependency Map

```
main.py
  ├── config.py
  └── src/api/routes.py
        ├── src/chain/rag_chain.py
        │     ├── src/retrieval/retriever.py
        │     │     ├── src/embeddings/embedder.py
        │     │     └── src/vectorstore/faiss_store.py
        │     ├── src/llm/nvidia_llm.py
        │     └── src/memory/conversation.py
        └── src/ingestion/pdf_loader.py
              └── src/ingestion/chunker.py
```

---

## 5. Phase 1: Environment Setup — COMPLETED

### What We Built
Virtual environment, folder structure, configuration system, and verified the server starts.

### Architecture

```
┌─────────────────────────────────────────┐
│           config.py (Settings)          │
│                                         │
│  ┌─────────┐    ┌──────────────────┐   │
│  │ .env     │───▶│ Pydantic         │   │
│  │ (secrets)│    │ BaseSettings     │   │
│  └─────────┘    │                  │   │
│                  │ Validates types  │   │
│                  │ Loads defaults   │   │
│                  └──────────────────┘   │
│                         │               │
│                         ▼               │
│                  settings (singleton)    │
└─────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│             main.py (FastAPI)           │
│                                         │
│  app = FastAPI(title="RAG QA System")  │
│  @app.get("/health") → status + model  │
└─────────────────────────────────────────┘
```

### Code — config.py

```python
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load .env file into environment variables
load_dotenv()


class Settings(BaseSettings):
    # NVIDIA API key for LLM access
    nvidia_api_key: str = os.getenv("NVIDIA_API_KEY", "")

    # Embedding model configuration
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dimension: int = 384  # Fixed for MiniLM-L6-v2

    # LLM model configuration
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "meta/llama-3.1-8b-instruct")

    # FAISS index persistence path
    faiss_index_path: str = os.getenv("FAISS_INDEX_PATH", "indexes/faiss_index")

    # Text chunking parameters
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Retrieval parameters
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Server configuration
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))

    # Directories
    data_dir: Path = Path("data")
    index_dir: Path = Path("indexes")

    class Config:
        env_file = ".env"
        extra = "ignore"  # Ignore unknown env vars


# Create singleton instance
settings = Settings()

# Ensure directories exist
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.index_dir.mkdir(parents=True, exist_ok=True)
```

### Code — main.py

```python
from fastapi import FastAPI
from config import settings

app = FastAPI(title="RAG Document QA System", version="1.0.0")


@app.get("/health")
def health_check():
    return {"status": "healthy", "model": settings.llm_model_name}
```

### Code — .env

```
NVIDIA_API_KEY=your_nvidia_api_key_here
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
LLM_MODEL_NAME=meta/llama-3.1-8b-instruct
FAISS_INDEX_PATH=indexes/faiss_index
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
API_HOST=0.0.0.0
API_PORT=8000
```

### Code — requirements.txt

```
fastapi==0.139.2
uvicorn==0.51.0
python-multipart==0.0.32
python-dotenv==1.2.2
pydantic==2.13.4
pydantic-settings==2.14.2
pypdf==6.14.2
langchain==1.3.14
langchain-core==1.4.9
langchain-community==0.4.2
langchain-text-splitters==1.1.2
langchain-nvidia-ai-endpoints==1.4.3
sentence-transformers==5.6.0
torch==2.13.0
faiss-cpu==1.14.3
numpy>=1.26.0
scikit-learn>=1.3.0
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **Pydantic BaseSettings** | Type-safe, validates on startup, auto-loads `.env` |
| **Singleton `settings`** | One instance imported everywhere — consistent config |
| **`Path` for directories** | Cross-platform, supports `/` and `\` |
| **`mkdir(parents=True, exist_ok=True)`** | Creates dirs if missing, doesn't error if exists |
| **`extra = "ignore"`** | Tolerant of unknown env vars in different environments |

### Alternative Approaches

| Approach | Tradeoff |
|---|---|
| Raw `os.getenv()` | No validation, type casting errors at runtime |
| YAML config files | Good for complex configs, bad for secrets |
| Hydra/OmegaConf | Powerful for ML experiments, overkill here |
| Docker env vars | Better for production, harder for local dev |

### Interview Questions — Phase 1

**Q: Why use virtual environments?**
> Isolates project dependencies. Prevents version conflicts between projects. Makes deployments reproducible. Without it, Project A might need `fastapi==0.100` while Project B needs `fastapi==0.110`.

**Q: What's the difference between `.env` and `.env.example`?**
> `.env` contains actual secrets (gitignored). `.env.example` is a template checked into git so other developers know what variables are needed without seeing real secrets.

**Q: Why Pydantic BaseSettings over plain dataclasses?**
> BaseSettings inherits from Pydantic BaseModel, giving you type validation, serialization, and `.env` loading. Plain dataclasses don't validate types at construction time.

**Q: What does `load_dotenv()` do?**
> Reads the `.env` file and loads its key-value pairs into `os.environ`. After calling it, `os.getenv("KEY")` returns the value from `.env`.

**Q: Why is `config.py` a singleton pattern?**
> Creating one `settings` instance at module level means every file that imports it gets the same validated config. No duplication, no inconsistencies.

### Common Mistakes — Phase 1

1. **Committing `.env` to git** — Always add `.env` to `.gitignore`
2. **No `.env.example`** — New devs won't know what variables exist
3. **Hardcoding paths** — Use `pathlib.Path` for OS compatibility
4. **Not validating config at startup** — Bad config should fail immediately
5. **Using `0.0.0.0` in production** — Only for dev; use proper host in prod

---

## 6. Phase 2: PDF Loader & Text Extraction — COMPLETED

### What We're Building
A module that takes a PDF file path, extracts text from every page, and returns structured document objects.

### Architecture

```
┌──────────────────────────────────────────────┐
│                 pdf_loader.py                 │
│                                              │
│  Input: file_path (str/Path)                 │
│                                              │
│  ┌────────────────────────────────────────┐  │
│  │  PyPDF2/pypdf PdfReader                │  │
│  │                                        │  │
│  │  for page in pdf.pages:                │  │
│  │      text = page.extract_text()        │  │
│  │      → Raw text string                 │  │
│  └────────────────────────────────────────┘  │
│                                              │
│  Output: List[Document]                      │
│  Each Document has:                          │
│    - page_content: str                       │
│    - metadata: {"source": filename,          │
│                 "page": page_number,          │
│                 "total_pages": N}             │
└──────────────────────────────────────────────┘
```

### Data Flow

```
PDF File → PdfReader → Pages → extract_text() → Raw Text → Document(page_content, metadata)
```

### Code — src/ingestion/pdf_loader.py

```python
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf(file_path: str | Path) -> List[Document]:
    """
    Load a PDF file and extract text from each page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        List of LangChain Document objects, one per page.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    if not file_path.suffix.lower() == ".pdf":
        raise ValueError(f"Expected PDF file, got: {file_path.suffix}")

    reader = PdfReader(str(file_path))
    documents = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        # Skip empty pages
        if not text or not text.strip():
            continue

        doc = Document(
            page_content=text.strip(),
            metadata={
                "source": file_path.name,
                "page": page_num,
                "total_pages": len(reader.pages),
            },
        )
        documents.append(doc)

    return documents


def load_pdfs(file_paths: List[str | Path]) -> List[Document]:
    """
    Load multiple PDF files.

    Args:
        file_paths: List of paths to PDF files.

    Returns:
        Combined list of Document objects from all PDFs.
    """
    all_documents = []
    for file_path in file_paths:
        docs = load_pdf(file_path)
        all_documents.extend(docs)
    return all_documents
```

### How LangChain Simplifies This

```python
# Without LangChain — manual PyPDF handling
from pypdf import PdfReader

reader = PdfReader("document.pdf")
texts = []
for page in reader.pages:
    texts.append(page.extract_text())

# With LangChain — one line
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("document.pdf")
docs = loader.load()  # Returns List[Document] with metadata
```

LangChain's `PyPDFLoader` handles:
- Page splitting
- Metadata extraction (source, page number)
- Empty page filtering
- Error handling

**We implement it manually first** to understand what's happening under the hood.

### Why LangChain Document Object?

```python
# LangChain Document — the universal data structure
Document(
    page_content="The revenue grew 15% in Q3...",  # The actual text
    metadata={
        "source": "annual_report.pdf",  # Where it came from
        "page": 5,                       # Which page
    }
)
```

This standard format means every component (chunker, embedder, retriever) works with the same structure.

### Why This Design?

| Decision | Reasoning |
|---|---|
| **One Document per page** | Natural boundary, preserves page-level metadata |
| **Metadata from the start** | Critical for source citations later |
| **Skip empty pages** | Prevents noise in embeddings |
| **Validate file exists** | Fail fast with clear error |
| **Both load_pdf and load_pdfs** | Single and batch processing |

### Alternative Approaches

| Approach | Tradeoff |
|---|---|
| **LangChain PyPDFLoader** | Simpler, but less control over metadata |
| **PyMuPDF (fitz)** | Better text extraction quality, but C dependency |
| **pdfplumber** | Better table extraction, slower |
| **Unstructured.io** | Most powerful, heavy dependency |
| **OCR (Tesseract)** | Handles scanned PDFs, much slower |

### Interview Questions — Phase 2

**Q: Why extract text per page instead of the entire document?**
> Preserves page-level metadata for citations. Allows page-specific filtering. Prevents one massive string that loses document structure.

**Q: What are Document objects and why use them?**
> LangChain's `Document` is a standardized container with `page_content` (text) and `metadata` (dict). Every LangChain component expects this format, enabling plug-and-play compatibility.

**Q: How do you handle scanned PDFs (images)?**
> OCR is needed. Use `pytesseract` (Tesseract OCR) or cloud services (AWS Textract, Google Vision). This adds significant processing time and complexity.

**Q: What metadata should you extract from a PDF?**
> Source filename, page number, total pages, author (if available), creation date. Metadata is critical for source citations and filtering.

**Q: What if a PDF has no extractable text (scanned)?**
> Detect this by checking if extracted text is empty/whitespace-only. Fall back to OCR pipeline. Log a warning for the user.

### Common Mistakes — Phase 2

1. **Not handling empty pages** — Results in empty chunks that waste embedding compute
2. **Ignoring encoding issues** — Some PDFs have special characters that break extraction
3. **Losing metadata early** — If you don't track source/page, you can't cite sources later
4. **Not validating file type** — A user could upload a `.txt` file renamed to `.pdf`
5. **Loading entire PDF into memory** — Use lazy loading for large documents

---

## 7. Phase 3: Chunking — COMPLETED

### What We're Building
A module that splits extracted text into smaller, overlapping chunks suitable for embedding and retrieval.

### Why Chunking?

LLMs have limited context windows. Embedding models have optimal input lengths. Large documents need to be split into manageable pieces.

```
Full Document (50,000 chars)
  │
  ▼ Too large for embedding model
  │
  ├── Chunk 1 (1000 chars, with 200 char overlap from prev)
  ├── Chunk 2 (1000 chars, with 200 char overlap)
  ├── Chunk 3 (1000 chars, with 200 char overlap)
  └── ...
```

### Architecture

```
┌──────────────────────────────────────────────────────┐
│                  chunker.py                           │
│                                                      │
│  Input: List[Document] (from PDF loader)             │
│                                                      │
│  ┌────────────────────────────────────────────────┐  │
│  │  RecursiveCharacterTextSplitter                 │  │
│  │                                                │  │
│  │  separators=["\n\n", "\n", ". ", " ", ""]     │  │
│  │  chunk_size=1000                               │  │
│  │  chunk_overlap=200                             │  │
│  │                                                │  │
│  │  Tries to split on paragraph boundaries first  │  │
│  │  Falls back to sentences, then words           │  │
│  └────────────────────────────────────────────────┘  │
│                                                      │
│  Output: List[Document] (smaller chunks)             │
│  Each chunk inherits parent metadata                 │
└──────────────────────────────────────────────────────┘
```

### Data Flow

```
List[Document] (per-page docs)
  │
  ▼ text_splitter.split_documents(docs)
  │
List[Document] (per-chunk docs, with inherited metadata)
  │
  ▼ Each chunk has:
  │   - page_content: "chunk of text..."
  │   - metadata: {source, page, total_pages, chunk_index}
```

### Code — src/ingestion/chunker.py

```python
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import settings


def create_splitter(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """
    Create a text splitter with configured parameters.

    Args:
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters to overlap between chunks.

    Returns:
        Configured RecursiveCharacterTextSplitter.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )


def chunk_documents(
    documents: List[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[Document]:
    """
    Split documents into smaller chunks.

    Args:
        documents: List of Document objects to chunk.
        chunk_size: Override default chunk size.
        chunk_overlap: Override default overlap.

    Returns:
        List of chunked Document objects with preserved metadata.
    """
    splitter = create_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(documents)

    # Add chunk index to metadata
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    return chunks
```

### Understanding RecursiveCharacterTextSplitter

This is the **most important** splitter to understand:

```
Text: "The company reported revenue of $5M in Q1.\n\nThe growth rate was 15%.\n\n
        In Q2, revenue increased to $6M.\n\nThis represents a 20% increase."

Split attempts (chunk_size=50, overlap=10):

Step 1: Try splitting on "\n\n" (paragraphs)
  → "The company reported revenue of $5M in Q1." (43 chars ✓)
  → "The growth rate was 15%." (24 chars ✓)
  → "In Q2, revenue increased to $6M." (32 chars ✓)
  → "This represents a 20% increase." (31 chars ✓)

Step 2: If a chunk > chunk_size, try splitting on "\n"
Step 3: If still too large, split on ". "
Step 4: If still too large, split on " "
Step 5: Last resort: split on ""
```

**Why "recursive"?** Because it recursively tries finer-grained separators.

### Understanding Chunk Size & Overlap

```
Chunk Size: 1000 characters
Chunk Overlap: 200 characters

Chunk 1: [====================1000 chars====================]
Chunk 2:                    [====================1000 chars====================]
                            |<-200 overlap->|

Why overlap?
- Sentences span chunk boundaries
- Overlap ensures context isn't lost at boundaries
- Without overlap: "The revenue was" | "15 million" → broken context
- With overlap: "The revenue was 15 million" appears in one chunk
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **RecursiveCharacterTextSplitter** | Best for natural text. Respects document structure. |
| **chunk_size=1000** | Balances context richness vs. embedding quality |
| **chunk_overlap=200** | Prevents context loss at boundaries (20% of chunk_size) |
| **Keep metadata from parent** | Each chunk knows which page/document it came from |
| **Add chunk_index** | Enables ordered reconstruction of document |

### Alternative Approaches

| Approach | Tradeoff |
|---|---|
| **CharacterTextSplitter** | Splits on fixed chars only. Ignores structure. |
| **TokenTextSplitter** | Splits by tokens, not chars. Better for LLM context limits. |
| **SemanticChunker** | Splits on semantic boundaries. Expensive (needs embeddings). |
| **MarkdownHeaderTextSplitter** | Best for Markdown docs. Not for PDFs. |
| **Custom regex splitting** | Domain-specific. E.g., split on section headers. |

### Interview Questions — Phase 3

**Q: Why chunk documents instead of embedding the entire text?**
> Embedding models have input limits (512 tokens for many models). Large texts lose semantic meaning when compressed into one vector. Smaller chunks enable precise retrieval.

**Q: What's the ideal chunk size?**
> Depends on the use case. For QA: 500-1500 chars. For summarization: 2000-4000. For code: entire functions. Rule of thumb: chunk_size should be 2-4x the typical query length.

**Q: Why overlap between chunks?**
> Prevents information loss at chunk boundaries. If a sentence is split across two chunks, neither chunk contains the complete information. Overlap ensures important context appears in at least one chunk.

**Q: What's the difference between token-based and character-based splitting?**
> Character-based counts raw characters. Token-based counts LLM tokens (words/subwords). Token-based is more accurate for LLM context windows but requires a tokenizer.

**Q: How do you choose chunk_size?**
> Consider: embedding model input limit, LLM context window, average query length, document type. Start with 1000 chars, evaluate retrieval quality, adjust.

### Common Mistakes — Phase 3

1. **Chunk size too large** — Embeddings become diluted, retrieval imprecise
2. **Chunk size too small** — Loses context, too many chunks to retrieve
3. **No overlap** — Broken sentences across chunks
4. **Not preserving metadata** — Can't trace back to source document/page
5. **Using wrong splitter** — CharacterTextSplitter for structured docs

---

## 8. Phase 4: Embeddings — COMPLETED

### What We're Building
A module that converts text chunks into dense vector representations (embeddings) that capture semantic meaning.

### What Are Embeddings?

An embedding is a list of numbers (vector) that represents the meaning of text.

```
"The cat sat on the mat" → [0.23, -0.15, 0.87, ..., 0.42]  (384 numbers)
"The feline rested on the rug" → [0.22, -0.14, 0.85, ..., 0.43]  (similar!)
"The stock market crashed" → [-0.67, 0.91, -0.12, ..., 0.08]  (very different!)
```

**Key insight**: Similar meanings → vectors close together in space.

### Architecture

```
┌────────────────────────────────────────────────────────┐
│                   embedder.py                          │
│                                                        │
│  ┌──────────────────────────────────────────────────┐  │
│  │  HuggingFace Embedding Model                     │  │
│  │  (sentence-transformers/all-MiniLM-L6-v2)        │  │
│  │                                                  │  │
│  │  Input: "The revenue grew 15%..."                │  │
│  │                                                  │  │
│  │  Tokenize → Transformer → Pooling → Normalize    │  │
│  │                                                  │  │
│  │  Output: [0.023, -0.015, 0.087, ...] (384 dims) │  │
│  └──────────────────────────────────────────────────┘  │
│                                                        │
│  Methods:                                              │
│  - embed_query(text) → List[float]                    │
│  - embed_documents(docs) → List[List[float]]          │
└────────────────────────────────────────────────────────┘
```

### Data Flow

```
Text Chunk: "The company reported revenue of $5M"
  │
  ▼ Tokenization
  │ ["[CLS]", "the", "company", "reported", "revenue", "of", "$", "5", "m", "[SEP]"]
  ▼ Transformer Network (6 layers, 384 hidden)
  │ Token embeddings → Contextual embeddings
  ▼ Mean Pooling
  │ Average all token embeddings → single vector
  ▼ L2 Normalization
  │ Scale vector to unit length
  ▼
Vector: [0.023, -0.015, 0.087, ..., 0.042]  (384 dimensions)
```

### Code — src/embeddings/embedder.py

```python
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from config import settings


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Get or create the HuggingFace embedding model.

    Returns:
        HuggingFaceEmbeddings instance configured from settings.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


class EmbeddingService:
    """Service for generating embeddings from text."""

    def __init__(self):
        self.embeddings = get_embeddings()

    def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query string.

        Args:
            text: The query text to embed.

        Returns:
            List of floats representing the embedding vector.
        """
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed multiple document texts.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        return self.embeddings.embed_documents(texts)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return settings.embedding_dimension


# Singleton instance
embedding_service = EmbeddingService()
```

### Understanding the Model

```
sentence-transformers/all-MiniLM-L6-v2

Architecture: Transformer (6 layers, 12 heads, 384 hidden)
Parameters: 22.7M
Model Size: ~80MB
Max Tokens: 512
Output Dimension: 384
Speed: ~2000 sentences/sec on CPU

Why this model?
- Fast enough for real-time
- Good quality for English text
- Small enough to load on any machine
- Well-tested in production
```

### How LangChain Simplifies This

```python
# Without LangChain
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
vectors = model.encode(["text1", "text2"])

# With LangChain
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectors = embeddings.embed_documents(["text1", "text2"])
```

LangChain adds:
- Standard interface (`embed_query`, `embed_documents`)
- Integration with vector stores
- Caching
- Async support

### Why This Design?

| Decision | Reasoning |
|---|---|
| **HuggingFace** | Free, runs locally, no API costs |
| **MiniLM-L6-v2** | Best speed/quality ratio for CPU |
| **normalize_embeddings=True** | Enables cosine similarity via dot product |
| **Singleton pattern** | Model loads once (takes ~2s), reused everywhere |
| **device="cpu"** | No GPU required, works everywhere |

### Alternative Approaches

| Approach | Tradeoff |
|---|---|
| **OpenAI embeddings** | High quality, but paid + requires API |
| **Cohere embeddings** | Good quality, paid |
| **BGE-large** | Higher quality, 3x slower, 1GB model |
| **NVIDIA embeddings** | Good quality, requires API key |
| **Instructor embeddings** | Task-specific, more complex |

### Interview Questions — Phase 4

**Q: What are embeddings and why do we need them?**
> Embeddings convert text into numerical vectors that capture semantic meaning. They enable similarity search — finding text with similar meaning, not just matching keywords.

**Q: Why 384 dimensions? What does it mean?**
> The model outputs 384 floating-point numbers per text. This is a design choice of the MiniLM architecture. More dimensions = more expressive but slower. 384 is a good balance.

**Q: How does similarity search work with embeddings?**
> Two common methods: Cosine similarity (angle between vectors), L2 distance (Euclidean distance), Dot product. We use cosine similarity (via normalized vectors).

**Q: What is the difference between `embed_query` and `embed_documents`?**
> Both use the same model. `embed_query` is optimized for search queries. `embed_documents` batch-processes multiple texts. Some models treat queries differently from documents.

**Q: Why normalize embeddings?**
> Normalization scales vectors to unit length, so cosine similarity becomes a simple dot product. This is faster and more numerically stable.

**Q: Can you use different embedding models for documents vs. queries?**
> Generally no — they must use the same model. If you embed documents with model A and queries with model B, the vectors are in different spaces and similarity is meaningless.

### Common Mistakes — Phase 4

1. **Loading model on every request** — Takes 2-3 seconds. Load once, reuse.
2. **Not normalizing** — Cosine similarity doesn't work correctly without normalization
3. **Using wrong dimension** — FAISS index dimension must match embedding dimension
4. **Embedding entire documents** — Should embed chunks, not full docs
5. **Not handling long texts** — Model has 512 token limit; truncate or split

---

## 9. Phase 5: FAISS Vector Store — COMPLETED

### What We're Building
A module that creates, stores, loads, and searches a FAISS vector index.

### What is FAISS?

FAISS (Facebook AI Similarity Search) is a library for efficient similarity search of dense vectors.

```
Traditional Database:
  SELECT * FROM documents WHERE text LIKE '%revenue%'  (keyword search)

FAISS:
  Query vector → Find K nearest vectors in 384D space  (semantic search)
```

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   faiss_store.py                          │
│                                                          │
│  ┌──────────────────────────────────────────────────┐    │
│  │  FAISS Index (IndexFlatIP — Inner Product)       │    │
│  │                                                  │    │
│  │  Dimension: 384                                  │    │
│  │  Type: Flat (exact search, no approximation)     │    │
│  │                                                  │    │
│  │  ┌────────────────────────────────────────┐      │    │
│  │  │  Vectors stored:                       │      │    │
│  │  │  [0.023, -0.015, ...] → chunk 0       │      │    │
│  │  │  [-0.067, 0.091, ...] → chunk 1       │      │    │
│  │  │  [0.045, 0.012, ...] → chunk 2        │      │    │
│  │  │  ...                                   │      │    │
│  │  └────────────────────────────────────────┘      │    │
│  └──────────────────────────────────────────────────┘    │
│                                                          │
│  Methods:                                                │
│  - create_index(chunks, embeddings) → FAISS index       │
│  - save_index(index, path) → persist to disk            │
│  - load_index(path) → FAISS index from disk             │
│  - search(index, query_vector, top_k) → results         │
└──────────────────────────────────────────────────────────┘
```

### Data Flow

```
Ingestion:
  Chunks + Embeddings → FAISS Index (in memory)
  FAISS Index → Save to disk (indexes/faiss_index.faiss)

Query:
  Query Embedding → FAISS Search → Top-K indices
  Top-K indices → Map to Chunks → Return results
```

### Code — src/vectorstore/faiss_store.py

```python
import os
from pathlib import Path
from typing import List, Tuple
import faiss
import numpy as np
from langchain_core.documents import Document
from config import settings


class FAISSVectorStore:
    """FAISS-based vector store for document chunks."""

    def __init__(self, dimension: int | None = None):
        """
        Initialize the vector store.

        Args:
            dimension: Embedding dimension. Defaults to settings.
        """
        self.dimension = dimension or settings.embedding_dimension
        self.index: faiss.Index | None = None
        self.chunks: List[Document] = []

    def create_index(self, chunks: List[Document], embeddings: List[List[float]]) -> faiss.Index:
        """
        Create a FAISS index from chunks and their embeddings.

        Args:
            chunks: List of Document chunks.
            embeddings: Corresponding embedding vectors.

        Returns:
            Created FAISS index.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) count mismatch")

        if len(chunks) == 0:
            raise ValueError("Cannot create index from empty data")

        # Convert to numpy array
        vectors = np.array(embeddings, dtype=np.float32)

        # Create index — IndexFlatIP for cosine similarity with normalized vectors
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)

        # Store chunks for retrieval
        self.chunks = chunks

        return self.index

    def save_index(self, index_path: str | Path | None = None) -> Path:
        """
        Save FAISS index and chunks to disk.

        Args:
            index_path: Path to save the index. Defaults to settings.

        Returns:
            Path where index was saved.
        """
        if self.index is None:
            raise RuntimeError("No index to save. Call create_index first.")

        index_path = Path(index_path or settings.faiss_index_path)
        index_path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(index_path) + ".faiss")

        # Save chunks metadata (for reconstruction)
        import pickle
        with open(str(index_path) + ".chunks", "wb") as f:
            pickle.dump(self.chunks, f)

        return index_path

    def load_index(self, index_path: str | Path | None = None) -> bool:
        """
        Load FAISS index and chunks from disk.

        Args:
            index_path: Path to load from. Defaults to settings.

        Returns:
            True if loaded successfully, False otherwise.
        """
        index_path = Path(index_path or settings.faiss_index_path)
        faiss_path = str(index_path) + ".faiss"
        chunks_path = str(index_path) + ".chunks"

        if not os.path.exists(faiss_path) or not os.path.exists(chunks_path):
            return False

        # Load FAISS index
        self.index = faiss.read_index(faiss_path)

        # Load chunks
        import pickle
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)

        return True

    def search(
        self, query_embedding: List[float], top_k: int | None = None
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Query vector.
            top_k: Number of results to return.

        Returns:
            List of (Document, score) tuples, sorted by relevance.
        """
        if self.index is None:
            raise RuntimeError("No index loaded. Call create_index or load_index first.")

        top_k = top_k or settings.top_k
        top_k = min(top_k, self.index.ntotal)

        query_vector = np.array([query_embedding], dtype=np.float32)

        # Search
        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            results.append((self.chunks[idx], float(dist)))

        return results

    @property
    def size(self) -> int:
        """Return the number of vectors in the index."""
        return self.index.ntotal if self.index else 0


# Singleton instance
vector_store = FAISSVectorStore()
```

### Understanding FAISS Index Types

```
IndexFlatIP (Inner Product / Cosine Similarity):
  - Exact search (no approximation)
  - Slow for millions of vectors
  - Perfect for our use case (< 100K chunks)

IndexIVFFlat (Inverted File Index):
  - Approximate search (faster)
  - Needs training phase
  - Good for 100K-10M vectors

IndexHNSW (Hierarchical Navigable Small World):
  - Approximate search
  - Best recall/speed tradeoff
  - Good for 10K-100M vectors

IndexPQ (Product Quantization):
  - Compresses vectors (memory efficient)
  - Some accuracy loss
  - Good for > 10M vectors
```

### How LangChain Simplifies This

```python
# Without LangChain
import faiss
import numpy as np

index = faiss.IndexFlatIP(384)
vectors = np.array(embeddings, dtype=np.float32)
index.add(vectors)

# With LangChain
from langchain_community.vectorstores import FAISS

vectorstore = FAISS.from_documents(chunks, embeddings)
results = vectorstore.similarity_search("query", k=5)
```

LangChain adds:
- Automatic index creation
- Metadata filtering
- Save/load methods
- Integration with retrievers

**We implement manually** to understand FAISS internals.

### Interview Questions — Phase 5

**Q: What is FAISS and why use it?**
> Facebook AI Similarity Search. A library for efficient similarity search. Fast, local, no server needed. Alternatives: Pinecone, Weaviate, Qdrant (all require running servers).

**Q: What is the difference between FAISS and a vector database?**
> FAISS is a library (in-process). Vector databases (Pinecone, Weaviate) are services with REST APIs, persistence, filtering, and scaling. FAISS is simpler and faster for small-medium projects.

**Q: Why IndexFlatIP instead of IndexFlatL2?**
> IndexFlatIP with normalized vectors equals cosine similarity. Cosine similarity is better for text (focuses on direction, not magnitude). L2 (Euclidean) is affected by vector magnitude.

**Q: How do you persist a FAISS index?**
> Use `faiss.write_index()` to save to disk. Also save chunk metadata (via pickle) to reconstruct Document objects from indices.

**Q: What happens when you add new documents?**
> Option 1: Add vectors to existing index (`index.add()`). Option 2: Rebuild entire index. Option 1 is faster but may need periodic rebuilding for optimal performance.

### Common Mistakes — Phase 5

1. **Dimension mismatch** — Embedding dimension must exactly match FAISS index dimension
2. **Not saving chunks metadata** — FAISS only stores vectors; you need chunks separately
3. **Using IndexFlatIP with unnormalized vectors** — Gives wrong results
4. **Not checking if index exists before loading** — Causes crashes
5. **Forgetting to load index before searching** — No index = no results

---

## 10. Phase 6: Retrieval — COMPLETED

### What We're Building
A module that takes a user query, embeds it, searches FAISS, and returns the most relevant chunks with metadata.

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    retriever.py                           │
│                                                          │
│  Input: query (str)                                      │
│                                                          │
│  ┌──────────────────────────────────────────────────┐    │
│  │  Step 1: Embed Query                             │    │
│  │  query → embedding_service → query_vector        │    │
│  └──────────────────────────────────────────────────┘    │
│                     │                                    │
│                     ▼                                    │
│  ┌──────────────────────────────────────────────────┐    │
│  │  Step 2: FAISS Search                            │    │
│  │  query_vector → vector_store → top_k results     │    │
│  └──────────────────────────────────────────────────┘    │
│                     │                                    │
│                     ▼                                    │
│  ┌──────────────────────────────────────────────────┐    │
│  │  Step 3: Filter & Format                         │    │
│  │  Deduplicate, format metadata, rank by score     │    │
│  └──────────────────────────────────────────────────┘    │
│                     │                                    │
│                     ▼                                    │
│  Output: List[RetrievedChunk]                           │
│  - chunk_text: str                                       │
│  - score: float                                          │
│  - source: str                                           │
│  - page: int                                             │
└──────────────────────────────────────────────────────────┘
```

### Data Flow

```
User Query: "What was the revenue in Q3?"
  │
  ▼ embed_query()
  │ query_vector: [0.023, -0.015, ...]
  ▼ vector_store.search(query_vector, top_k=5)
  │ [(chunk1, 0.95), (chunk2, 0.87), ...]
  ▼ Format results
  │ [RetrievedChunk(text="...", score=0.95, source="report.pdf", page=3), ...]
  ▼
List[RetrievedChunk]
```

### Code — src/retrieval/retriever.py

```python
from dataclasses import dataclass
from typing import List
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import vector_store
from config import settings


@dataclass
class RetrievedChunk:
    """A chunk retrieved from the vector store with relevance metadata."""
    text: str
    score: float
    source: str
    page: int
    chunk_index: int


class Retriever:
    """Retrieves relevant document chunks for a given query."""

    def __init__(self):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self, query: str, top_k: int | None = None
    ) -> List[RetrievedChunk]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User query string.
            top_k: Number of chunks to retrieve.

        Returns:
            List of RetrievedChunk objects sorted by relevance.
        """
        top_k = top_k or settings.top_k

        # Step 1: Embed the query
        query_embedding = self.embedding_service.embed_query(query)

        # Step 2: Search FAISS
        results = self.vector_store.search(query_embedding, top_k)

        # Step 3: Format results
        retrieved = []
        for doc, score in results:
            chunk = RetrievedChunk(
                text=doc.page_content,
                score=score,
                source=doc.metadata.get("source", "unknown"),
                page=doc.metadata.get("page", 0),
                chunk_index=doc.metadata.get("chunk_index", 0),
            )
            retrieved.append(chunk)

        return retrieved

    def retrieve_context(self, query: str, top_k: int | None = None) -> str:
        """
        Retrieve and format chunks as a context string for LLM.

        Args:
            query: User query string.
            top_k: Number of chunks to retrieve.

        Returns:
            Formatted context string.
        """
        chunks = self.retrieve(query, top_k)

        if not chunks:
            return "No relevant context found."

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Source: {chunk.source}, Page {chunk.page}] "
                f"(Relevance: {chunk.score:.2f})\n{chunk.text}"
            )

        return "\n\n---\n\n".join(context_parts)


# Singleton instance
retriever = Retriever()
```

### Understanding Similarity Scores

```
Score Range (Normalized Inner Product): -1 to 1

1.0  = Perfect match (identical meaning)
0.8+ = Strong match (very relevant)
0.6+ = Moderate match (somewhat relevant)
0.4+ = Weak match (tangentially related)
<0.4 = Poor match (likely irrelevant)

Important: Higher score = more relevant
FAISS returns scores in descending order
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **Separate retriever from vector store** | Single responsibility: store handles vectors, retriever handles logic |
| **RetrievedChunk dataclass** | Structured output with all needed metadata |
| **retrieve_context() helper** | Formats chunks for LLM — common operation |
| **Configurable top_k** | Different queries need different amounts of context |

### Interview Questions — Phase 6

**Q: What is similarity search?**
> Finding the most similar items in a collection based on a distance metric. For embeddings, this means finding chunks whose vectors are closest to the query vector.

**Q: What is Top-K retrieval?**
> Retrieving the K most similar results. K=5 returns the 5 most relevant chunks. Larger K = more context but potentially more noise.

**Q: How do you determine the optimal Top-K?**
> Depends on: document density, query complexity, LLM context window. Start with 5, evaluate quality. Too low = missing info. Too low = noise overwhelms signal.

**Q: What is metadata filtering?**
> Filtering search results by metadata (e.g., source file, page number, date). FAISS doesn't natively support this — you filter post-search or use a vector DB with filtering support.

**Q: How do you handle when no relevant chunks are found?**
> Set a minimum score threshold (e.g., 0.5). If no chunks pass threshold, return "I don't have enough information to answer this question."

### Common Mistakes — Phase 6

1. **No minimum score threshold** — Returning irrelevant chunks as "relevant"
2. **Not deduplicating** — Same chunk from overlapping windows appearing multiple times
3. **Ignoring metadata** — Not tracking source/page for citations
4. **Hardcoding top_k** — Should be configurable per query type
5. **Not handling empty results** — Crashes or nonsensical LLM responses

---

## 11. Phase 7: Prompt Engineering — COMPLETED

### What We're Building
A module that constructs the system prompt and user prompt for the LLM, injecting retrieved context.

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    Prompt Construction                        │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  SYSTEM PROMPT (Fixed)                                 │  │
│  │  "You are a helpful assistant. Answer questions based  │  │
│  │   only on the provided context. If the context doesn't │  │
│  │   contain enough information, say so. Always cite      │  │
│  │   your sources."                                       │  │
│  └────────────────────────────────────────────────────────┘  │
│                           +                                  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  CONTEXT (Dynamic — from retrieval)                    │  │
│  │  [Source: report.pdf, Page 3] (Relevance: 0.95)        │  │
│  │  The company reported revenue of $5M in Q3...          │  │
│  │  ---                                                   │  │
│  │  [Source: report.pdf, Page 5] (Relevance: 0.87)        │  │
│  │  This represents a 15% increase from the previous...   │  │
│  └────────────────────────────────────────────────────────┘  │
│                           +                                  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │  USER QUESTION (Dynamic)                               │  │
│  │  "What was the revenue growth rate in Q3?"             │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

### Code — Prompt Templates

```python
SYSTEM_PROMPT = """You are a helpful document QA assistant. Your role is to answer questions based ONLY on the provided context.

Rules:
1. Answer ONLY based on the provided context. Do not use external knowledge.
2. If the context does not contain enough information to answer, say "I don't have enough information to answer this question based on the provided documents."
3. Always cite your sources by referencing the document name and page number.
4. Be concise and direct in your answers.
5. If multiple sources provide different information, mention both perspectives.
6. Do not make up or assume information not present in the context."""

CONTEXT_TEMPLATE = """Context from uploaded documents:
{context}

Question: {question}

Please provide a clear, concise answer based on the context above. Cite your sources."""

def build_prompt(question: str, context: str) -> dict:
    """
    Build the prompt for the LLM.

    Args:
        question: User's question.
        context: Retrieved context from documents.

    Returns:
        Dict with system_prompt and user_prompt.
    """
    return {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": CONTEXT_TEMPLATE.format(context=context, question=question),
    }
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **Separate system prompt** | Sets behavior/rules. LLM follows it consistently. |
| **"Answer ONLY from context"** | Prevents hallucination from training data |
| **Citation instruction** | Forces LLM to reference sources |
| **"I don't know" instruction** | Prevents hallucination when context is insufficient |

### Interview Questions — Phase 7

**Q: What is a system prompt?**
> Instructions given to the LLM that define its behavior, role, and constraints. It's processed before the user message and stays constant across the conversation.

**Q: Why instruct the LLM to only use provided context?**
> Without this, the LLM might answer from its training data, which could be outdated or wrong for your specific documents. This grounds the response in actual data.

**Q: What is hallucination in LLMs?**
> When an LLM generates plausible-sounding but factually incorrect information. RAG reduces this by providing real context, but the LLM can still hallucinate if not properly instructed.

**Q: How do you handle questions outside the document scope?**
> Include explicit instructions to say "I don't have enough information" when context is insufficient. Evaluate the retrieval score — if all scores are low, the question is likely out of scope.

### Common Mistakes — Phase 7

1. **Vague system prompt** — Leads to inconsistent outputs
2. **No citation instruction** — LLM won't cite sources voluntarily
3. **Not handling out-of-scope questions** — LLM hallucinates answers
4. **Too long context** — Exceeds LLM context window, truncated info
5. **No formatting instruction** — Outputs are unstructured

---

## 12. Phase 8: NVIDIA Llama Integration — COMPLETED

### What We're Building
A module that wraps the NVIDIA Llama API to generate responses from the LLM.

### Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   nvidia_llm.py                           │
│                                                          │
│  Input: system_prompt + user_prompt                      │
│                                                          │
│  ┌──────────────────────────────────────────────────┐    │
│  │  NVIDIA Llama API (meta/llama-3.1-8b-instruct)   │    │
│  │                                                  │    │
│  │  POST https://integrate.api.nvidia.com/v1/       │    │
│  │  Headers: Authorization: Bearer $API_KEY         │    │
│  │  Body: {                                         │    │
│  │    "model": "meta/llama-3.1-8b-instruct",       │    │
│  │    "messages": [                                 │    │
│  │      {"role": "system", "content": "..."},       │    │
│  │      {"role": "user", "content": "..."}          │    │
│  │    ],                                            │    │
│  │    "temperature": 0.3,                           │    │
│  │    "max_tokens": 1024                            │    │
│  │  }                                               │    │
│  └──────────────────────────────────────────────────┘    │
│                                                          │
│  Output: response text (str)                             │
└──────────────────────────────────────────────────────────┘
```

### Code — src/llm/nvidia_llm.py

```python
from typing import List, Dict
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from config import settings


class NVIDIAChatLLM:
    """Wrapper for NVIDIA Llama API via LangChain."""

    def __init__(self):
        self.llm = ChatNVIDIA(
            model=settings.llm_model_name,
            api_key=settings.nvidia_api_key,
            temperature=0.3,
            max_tokens=1024,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        Generate a response from the LLM.

        Args:
            system_prompt: System instructions.
            user_prompt: User message with context.
            temperature: Override default temperature.
            max_tokens: Override default max tokens.

        Returns:
            Generated text response.
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        # Create a new instance with overrides if needed
        llm = self.llm
        if temperature is not None or max_tokens is not None:
            kwargs = {}
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            llm = ChatNVIDIA(
                model=settings.llm_model_name,
                api_key=settings.nvidia_api_key,
                **kwargs,
            )

        response = llm.invoke(messages)
        return response.content


# Singleton instance
nvidia_llm = NVIDIAChatLLM()
```

### How NVIDIA API Works

```
1. Sign up at build.nvidia.com
2. Get free API key (1000 credits)
3. Make HTTP requests to:
   https://integrate.api.nvidia.com/v1/chat/completions

Header:
  Authorization: Bearer nvapi-xxxxx

Body:
  {
    "model": "meta/llama-3.1-8b-instruct",
    "messages": [
      {"role": "system", "content": "You are..."},
      {"role": "user", "content": "Answer this..."}
    ],
    "temperature": 0.3,
    "max_tokens": 1024
  }

Response:
  {
    "choices": [{
      "message": {"content": "Based on the context..."}
    }]
  }
```

### How LangChain Simplifies This

```python
# Without LangChain — raw HTTP
import httpx

response = httpx.post(
    "https://integrate.api.nvidia.com/v1/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": "meta/llama-3.1-8b-instruct",
        "messages": [...],
    },
)
answer = response.json()["choices"][0]["message"]["content"]

# With LangChain
from langchain_nvidia_ai_endpoints import ChatNVIDIA

llm = ChatNVIDIA(model="meta/llama-3.1-8b-instruct", api_key=api_key)
response = llm.invoke([SystemMessage(content="..."), HumanMessage(content="...")])
answer = response.content
```

LangChain adds:
- Unified interface (same as OpenAI, Anthropic, etc.)
- Streaming support
- Retry logic
- Token counting

### Why This Design?

| Decision | Reasoning |
|---|---|
| **LangChain ChatNVIDIA** | Standard interface, easy to swap to other providers |
| **temperature=0.3** | Low creativity for factual QA (0 = deterministic, 1 = creative) |
| **max_tokens=1024** | Prevents excessively long responses |
| **Separate LLM class** | Easy to change model/provider without touching other code |

### Alternative Approvals

| Approach | Tradeoff |
|---|---|
| **Raw HTTP requests** | More control, more code |
| **OpenAI SDK with NVIDIA** | NVIDIA supports OpenAI-compatible API |
| **langchain-openai** | Works with NVIDIA's OpenAI-compatible endpoint |
| **Groq (Llama)** | Faster inference, different pricing |

### Interview Questions — Phase 8

**Q: Why NVIDIA API instead of OpenAI?**
> NVIDIA offers free credits, supports open-source models (Llama), and provides access to multiple models. OpenAI requires payment and uses proprietary models.

**Q: What is temperature in LLMs?**
> Controls randomness. 0 = deterministic (same input → same output). 1 = creative (varied outputs). For factual QA, use low temperature (0.1-0.3).

**Q: What is max_tokens?**
> Maximum length of the generated response. Prevents the LLM from generating excessively long outputs that waste API credits and time.

**Q: How do you handle API rate limits?**
> Implement retry logic with exponential backoff. Use `tenacity` library. Cache responses for repeated queries. Monitor usage.

**Q: What happens if the API is down?**
> Return a graceful error message. Don't crash the application. Log the error. Consider fallback models.

### Common Mistakes — Phase 8

1. **Not handling API errors** — Network issues, rate limits, invalid keys
2. **Temperature too high for QA** — LLM invents facts
3. **Not setting max_tokens** — LLM generates excessively long responses
4. **Hardcoding API key** — Should come from .env
5. **Not testing with a simple prompt first** — Always verify API works before integrating

---

## 13. Phase 9: RAG Chain — COMPLETED

### What We're Building
The orchestration module that ties everything together: retrieves context, builds prompts, calls LLM, and returns answers with citations.

### Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        rag_chain.py                               │
│                                                                  │
│  Question → [Retriever] → Context                                │
│                │                                                 │
│                ▼                                                 │
│  [Prompt Builder] → System Prompt + User Prompt                  │
│                │                                                 │
│                ▼                                                 │
│  [NVIDIA LLM] → Generated Answer                                │
│                │                                                 │
│                ▼                                                 │
│  [RAGResponse] → answer + sources + metadata                     │
└──────────────────────────────────────────────────────────────────┘
```

### Code — src/chain/rag_chain.py

```python
from dataclasses import dataclass, field
from typing import List
from src.retrieval.retriever import retriever, RetrievedChunk
from src.llm.nvidia_llm import nvidia_llm


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""
    answer: str
    sources: List[dict] = field(default_factory=list)
    question: str = ""
    num_chunks_used: int = 0


class RAGChain:
    """Orchestrates the full RAG pipeline."""

    def __init__(self):
        self.retriever = retriever
        self.llm = nvidia_llm

    def invoke(self, question: str, top_k: int = 5) -> RAGResponse:
        """
        Run the full RAG pipeline.

        Args:
            question: User's question.
            top_k: Number of chunks to retrieve.

        Returns:
            RAGResponse with answer and source citations.
        """
        # Step 1: Retrieve relevant chunks
        chunks = self.retriever.retrieve(question, top_k)

        # Step 2: Build context
        context = self.retriever.retrieve_context(question, top_k)

        # Step 3: Build prompts
        from src.chain.prompts import build_prompt
        prompt = build_prompt(question, context)

        # Step 4: Generate answer
        answer = self.llm.generate(
            system_prompt=prompt["system_prompt"],
            user_prompt=prompt["user_prompt"],
        )

        # Step 5: Build source citations
        sources = []
        for chunk in chunks:
            sources.append({
                "text": chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text,
                "source": chunk.source,
                "page": chunk.page,
                "relevance_score": round(chunk.score, 3),
            })

        return RAGResponse(
            answer=answer,
            sources=sources,
            question=question,
            num_chunks_used=len(chunks),
        )


# Singleton instance
rag_chain = RAGChain()
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **Orchestrator pattern** | One class coordinates all components |
| **RAGResponse dataclass** | Structured output with everything client needs |
| **Separate prompts module** | Easy to iterate on prompt engineering |
| **Configurable top_k** | Different questions need different context amounts |

---

## 14. Phase 10: FastAPI — COMPLETED

### What We're Building
REST API endpoints for uploading documents, asking questions, and managing the system.

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    FastAPI Application                         │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────┐  ┌───────────┐  │
│  │  POST /upload     │  │  POST /ask        │  │  GET /docs │  │
│  │  (Ingest PDF)     │  │  (Query)          │  │  (Swagger) │  │
│  └──────────────────┘  └──────────────────┘  └───────────┘  │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────┐                 │
│  │  GET /health      │  │  GET /history     │                 │
│  │  (Status)         │  │  (Chat History)   │                 │
│  └──────────────────┘  └──────────────────┘                 │
│                                                              │
│  Routes → Services → Components                              │
└──────────────────────────────────────────────────────────────┘
```

### Code — src/api/schemas.py

```python
from pydantic import BaseModel
from typing import List, Optional


class AskRequest(BaseModel):
    question: str
    top_k: int = 5
    conversation_id: Optional[str] = None


class SourceChunk(BaseModel):
    text: str
    source: str
    page: int
    relevance_score: float


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    question: str
    num_chunks_used: int


class UploadResponse(BaseModel):
    message: str
    filename: str
    num_pages: int
    num_chunks: int


class HealthResponse(BaseModel):
    status: str
    model: str
    embedding_model: str
    index_size: int


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
```

### Code — src/api/routes.py

```python
from fastapi import APIRouter, UploadFile, File, HTTPException
from src.api.schemas import (
    AskRequest, AskResponse, UploadResponse,
    HealthResponse, ErrorResponse, SourceChunk
)
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import vector_store
from src.chain.rag_chain import rag_chain
from config import settings
import shutil
from pathlib import Path

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document for ingestion."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    # Save file to disk
    file_path = settings.data_dir / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # Load and chunk
        documents = load_pdf(file_path)
        chunks = chunk_documents(documents)

        # Embed and store
        texts = [c.page_content for c in chunks]
        embeddings = embedding_service.embed_documents(texts)

        # Add to vector store
        if vector_store.index is None:
            vector_store.create_index(chunks, embeddings)
        else:
            import numpy as np
            vector_store.index.add(np.array(embeddings, dtype=np.float32))
            vector_store.chunks.extend(chunks)

        return UploadResponse(
            message="Document uploaded and indexed successfully",
            filename=file.filename,
            num_pages=len(documents),
            num_chunks=len(chunks),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask a question about uploaded documents."""
    if vector_store.index is None or vector_store.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded. Please upload a PDF first."
        )

    try:
        response = rag_chain.invoke(request.question, request.top_k)

        return AskResponse(
            answer=response.answer,
            sources=[
                SourceChunk(**s) for s in response.sources
            ],
            question=response.question,
            num_chunks_used=response.num_chunks_used,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health and status."""
    return HealthResponse(
        status="healthy",
        model=settings.llm_model_name,
        embedding_model=settings.embedding_model_name,
        index_size=vector_store.size,
    )
```

### How LangChain Simplifies FastAPI

```python
# Without LangChain — manual chain
docs = load_pdf(file)
chunks = split_text(docs)
embeddings = embed(chunks)
index = create_faiss(embeddings)
results = search(index, query)
context = format_context(results)
answer = call_llm(context, question)

# With LangChain — chain
from langchain.chains import RetrievalQA

chain = RetrievalQA.from_chain_type(
    llm=nvidia_llm,
    retriever=faiss_retriever,
    chain_type="stuff",  # Concatenate all docs into one prompt
)
answer = chain.invoke({"query": question})
```

### Interview Questions — Phase 10

**Q: Why FastAPI over Flask/Django?**
> FastAPI: async support, auto-generated Swagger docs, Pydantic validation, 2-3x faster than Flask. Django: overkill for APIs, includes ORM/admin we don't need.

**Q: What is the difference between sync and async endpoints?**
> Sync: blocks the thread during I/O (file uploads, DB calls). Async: releases thread during I/O, handles more concurrent requests. Use `async def` for I/O-bound endpoints.

**Q: How do you handle file uploads in FastAPI?**
> Use `UploadFile` parameter. FastAPI handles multipart form data. Read with `file.file` (SpooledTemporaryFile). Save to disk or process in memory.

**Q: What is Pydantic and why use it for request/response models?**
> Pydantic validates and serializes data using Python type hints. FastAPI uses it to validate request bodies, generate API docs, and serialize responses.

**Q: How do you document a FastAPI API?**
> FastAPI auto-generates OpenAPI (Swagger) docs at `/docs`. Add `summary`, `description`, and `response_model` to endpoints for rich documentation.

---

## 15. Phase 11: Testing — COMPLETED

### What We're Building
Test suite covering unit tests for each component and integration tests for the full pipeline.

### Test Structure

```python
# tests/test_ingestion.py
import pytest
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents

class TestPDFLoader:
    def test_load_pdf_returns_documents(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        assert len(docs) > 0
        assert docs[0].page_content  # Not empty

    def test_load_nonexistent_pdf_raises(self):
        with pytest.raises(FileNotFoundError):
            load_pdf("nonexistent.pdf")

    def test_metadata_contains_source(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        assert "source" in docs[0].metadata
        assert "page" in docs[0].metadata


class TestChunker:
    def test_chunks_are_smaller_than_source(self, sample_docs):
        chunks = chunk_documents(sample_docs)
        for chunk in chunks:
            assert len(chunk.page_content) <= 1000

    def test_chunks_have_metadata(self, sample_docs):
        chunks = chunk_documents(sample_docs)
        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "chunk_index" in chunk.metadata

    def test_overlap_exists(self, sample_docs):
        chunks = chunk_documents(sample_docs, chunk_size=200, chunk_overlap=50)
        assert len(chunks) > len(sample_docs)  # More chunks than pages


# tests/test_embeddings.py
class TestEmbeddings:
    def test_embedding_dimension(self):
        from src.embeddings.embedder import embedding_service
        vec = embedding_service.embed_query("test")
        assert len(vec) == 384

    def test_similar_texts_have_similar_embeddings(self):
        from src.embeddings.embedder import embedding_service
        vec1 = embedding_service.embed_query("The revenue grew")
        vec2 = embedding_service.embed_query("Income increased")
        # Cosine similarity should be high
        import numpy as np
        sim = np.dot(vec1, vec2)
        assert sim > 0.5


# tests/test_api.py
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

class TestAPI:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_ask_without_documents(self):
        response = client.post("/ask", json={"question": "test"})
        assert response.status_code == 400
```

---

## 16. Phase 12: Conversation Memory — COMPLETED

### What We're Building
Chat history management to maintain context across multiple questions in a conversation.

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                  conversation.py                               │
│                                                              │
│  Conversation Store:                                          │
│  {                                                           │
│    "conv_123": [                                             │
│      {"role": "user", "content": "What is revenue?"},        │
│      {"role": "assistant", "content": "Revenue was $5M..."}, │
│      {"role": "user", "content": "How about Q4?"},           │
│    ]                                                         │
│  }                                                           │
│                                                              │
│  Methods:                                                    │
│  - add_message(conv_id, role, content)                       │
│  - get_history(conv_id) → List[dict]                         │
│  - build_context_with_history(query, history) → str           │
│  - clear_history(conv_id)                                     │
└──────────────────────────────────────────────────────────────┘
```

### Code — src/memory/conversation.py

```python
import uuid
from typing import List, Dict, Optional
from datetime import datetime


class ConversationMessage:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content
        self.timestamp = datetime.now()

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


class ConversationManager:
    """In-memory conversation history manager."""

    def __init__(self, max_history: int = 10):
        self.conversations: Dict[str, List[ConversationMessage]] = {}
        self.max_history = max_history

    def create_conversation(self) -> str:
        conv_id = str(uuid.uuid4())
        self.conversations[conv_id] = []
        return conv_id

    def add_message(self, conversation_id: str, role: str, content: str):
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        msg = ConversationMessage(role, content)
        self.conversations[conversation_id].append(msg)

        # Trim to max history
        if len(self.conversations[conversation_id]) > self.max_history:
            self.conversations[conversation_id] = \
                self.conversations[conversation_id][-self.max_history:]

    def get_history(self, conversation_id: str) -> List[dict]:
        messages = self.conversations.get(conversation_id, [])
        return [m.to_dict() for m in messages]

    def get_history_as_text(self, conversation_id: str) -> str:
        messages = self.get_history(conversation_id)
        lines = []
        for msg in messages:
            prefix = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {msg['content']}")
        return "\n".join(lines)

    def clear_history(self, conversation_id: str):
        self.conversations.pop(conversation_id, None)


# Singleton instance
conversation_manager = ConversationManager()
```

### Why This Design?

| Decision | Reasoning |
|---|---|
| **In-memory store** | Simple, fast. Production: use Redis/DB |
| **max_history=10** | Prevents context window overflow |
| **UUID conversation IDs** | Stateless, no sequence conflicts |
| **Trim old messages** | Prevents unbounded memory growth |

### Production Alternative: Redis

```python
import redis
import json

class RedisConversationManager:
    def __init__(self):
        self.redis = redis.Redis(host="localhost", port=6379, db=0)

    def add_message(self, conv_id, role, content):
        key = f"conversation:{conv_id}"
        self.redis.rpush(key, json.dumps({"role": role, "content": content}))
        self.redis.expire(key, 3600)  # TTL: 1 hour

    def get_history(self, conv_id):
        key = f"conversation:{conv_id}"
        messages = self.redis.lrange(key, 0, -1)
        return [json.loads(m) for m in messages]
```

---

## 17. Phase 13: Source Citations — COMPLETED

### What We're Building
Attribution system that traces every answer back to specific document pages.

### Architecture

```
RAG Response includes:
{
  "answer": "Revenue grew 15% in Q3...",
  "sources": [
    {
      "text": "The company reported revenue of $5M...",
      "source": "annual_report_2024.pdf",
      "page": 3,
      "relevance_score": 0.95
    },
    {
      "text": "This represents a 15% increase...",
      "source": "annual_report_2024.pdf",
      "page": 5,
      "relevance_score": 0.87
    }
  ]
}
```

### How Citations Flow

```
1. PDF Loader attaches metadata: {source: "file.pdf", page: 3}
2. Chunker preserves metadata: {source: "file.pdf", page: 3, chunk_index: 0}
3. Retriever returns chunks with metadata
4. RAG Chain formats sources in response
5. API returns structured source citations
6. Frontend displays: "Based on annual_report.pdf, page 3"
```

### Interview Questions — Phase 13

**Q: How do you ensure citation accuracy?**
> Metadata must be preserved at every pipeline stage. If metadata is lost during chunking, citations become impossible. Track source + page from PDF extraction through to response.

**Q: What if chunks from different documents conflict?**
> Mention both sources in the answer. Let the user decide. The LLM should say "Document A says X, while Document B says Y."

**Q: How do you handle multi-page chunks?**
> Store the starting page number. If a chunk spans pages, note both. Use the page where the majority of the content originates.

---

## 18. Phase 14: Error Handling — COMPLETED

### What We're Building
Comprehensive error handling for every failure mode in the system.

### Error Categories

```
┌─────────────────────────────────────────────────────────────┐
│                    Error Categories                          │
│                                                             │
│  Input Errors (4xx):                                        │
│  ├── No file uploaded                                      │
│  ├── File is not a PDF                                     │
│  ├── PDF is corrupted / unreadable                         │
│  ├── Question is empty                                     │
│  └── No documents uploaded yet                             │
│                                                             │
│  Processing Errors (5xx):                                   │
│  ├── PDF text extraction failed                            │
│  ├── Embedding generation failed                           │
│  ├── FAISS index corrupted                                 │
│  └── Memory limit exceeded                                 │
│                                                             │
│  External Service Errors (5xx):                             │
│  ├── NVIDIA API key invalid                                │
│  ├── NVIDIA API rate limited                               │
│  ├── NVIDIA API timeout                                    │
│  └── NVIDIA API down                                       │
└─────────────────────────────────────────────────────────────┘
```

### Error Handling Patterns

```python
# Pattern 1: Input validation
@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDFs accepted")

# Pattern 2: External service error
try:
    answer = llm.generate(prompt)
except Exception as e:
    logger.error(f"LLM API failed: {e}")
    raise HTTPException(status_code=503, detail="AI service temporarily unavailable")

# Pattern 3: Graceful degradation
try:
    chunks = retriever.retrieve(query)
except Exception:
    chunks = []  # Fallback: no context

# Pattern 4: Custom exception hierarchy
class RAGException(Exception):
    pass

class PDFProcessingError(RAGException):
    pass

class EmbeddingError(RAGException):
    pass

class LLMServiceError(RAGException):
    pass
```

---

## 19. Phase 15: Performance Optimization

### Optimization Strategies

```
┌─────────────────────────────────────────────────────────────┐
│                 Performance Optimizations                     │
│                                                             │
│  Embedding:                                                 │
│  ├── Cache embeddings for repeated texts                   │
│  ├── Batch embedding calls                                 │
│  └── Use GPU if available                                  │
│                                                             │
│  FAISS:                                                     │
│  ├── Use IndexIVFFlat for > 100K vectors                   │
│  ├── Pre-filter by metadata before vector search            │
│  └── Periodically rebuild index for optimal performance     │
│                                                             │
│  API:                                                       │
│  ├── Async endpoints for I/O-bound operations              │
│  ├── Connection pooling for external APIs                  │
│  └── Response caching (Redis)                              │
│                                                             │
│  LLM:                                                       │
│  ├── Streaming responses for better UX                     │
│  ├── Reduce context size (smarter retrieval)               │
│  └── Use faster models for simple questions                │
└─────────────────────────────────────────────────────────────┘
```

### Caching Example

```python
from functools import lru_cache

# Cache embedding model loading
@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Cache repeated queries
@lru_cache(maxsize=100)
def cached_embed(text: str):
    return embeddings.embed_query(text)
```

---

## 20. Master Interview Questions

### RAG Architecture

**Q: What is RAG and why is it important?**
> Retrieval-Augmented Generation combines document retrieval with LLM generation. It grounds LLM responses in real data, reducing hallucination and enabling answers about private/current data.

**Q: What are the main components of a RAG system?**
> Document ingestion (load, chunk, embed), vector store (FAISS), retrieval (similarity search), prompt construction, LLM generation, and response formatting with citations.

**Q: When would you NOT use RAG?**
> When the knowledge base is small enough to fine-tune. When real-time answers aren't needed. When the question doesn't require external knowledge (e.g., math, code execution).

**Q: How do you evaluate RAG quality?**
> Metrics: Answer relevance (does it answer the question?), Context relevance (did we retrieve the right chunks?), Faithfulness (is the answer grounded in context?). Use RAGAS framework.

**Q: What's the difference between RAG and fine-tuning?**
> RAG keeps knowledge external and retrievable. Fine-tuning embeds knowledge into model weights. RAG is cheaper, updatable, and more transparent. Fine-tuning is better for style/format.

### Embeddings & Vector DB

**Q: What makes a good embedding model?**
> Semantic understanding (similar meanings → similar vectors), speed (for real-time), dimension efficiency (lower = faster), domain specificity (general vs. specialized).

**Q: What is the curse of dimensionality?**
> As dimensions increase, distance metrics become less meaningful. All points become roughly equidistant. Solution: use dimensionality reduction or approximate nearest neighbor search.

**Q: FAISS vs Vector Databases?**
> FAISS: library, local, fast, no filtering. Vector DBs (Pinecone, Weaviate): services, managed, filtering, scaling, but require running infrastructure.

**Q: How do you handle document updates?**
> Option 1: Rebuild entire index (simple, slow). Option 2: Add new vectors, mark old ones as stale (fast, complex). Option 3: Versioned indices (balanced).

### LangChain

**Q: What problem does LangChain solve?**
> Provides a standard interface for LLM operations (chains, prompts, retrievers, memory). Reduces boilerplate. Enables composition of LLM components. Standardizes output parsing.

**Q: What is a LangChain Chain?**
> A sequence of calls that process data. Example: Retrieve → Format → Generate. Chains compose multiple components into a pipeline.

**Q: When would you NOT use LangChain?**
> Simple LLM calls (just use the API). Performance-critical applications (LangChain adds overhead). When you need full control over every detail.

**Q: What is LangChain's retriever interface?**
> A standard interface with `get_relevant_documents(query)` method. Any component that returns documents given a query is a retriever. FAISS, Pinecone, and custom implementations all use this interface.

### LLM Integration

**Q: How do you reduce LLM hallucination in RAG?**
> Ground responses in retrieved context. Include explicit instructions to only use provided context. Use low temperature. Set minimum relevance thresholds. Implement citation requirements.

**Q: What is temperature and when do you change it?**
> Controls randomness of token selection. 0 = always pick the most likely token (deterministic). 1 = sample from full distribution (creative). For QA: 0.1-0.3. For creative writing: 0.7-0.9.

**Q: How do you handle LLM context window limits?**
> Limit the amount of context. Use smarter retrieval (fewer, more relevant chunks). Summarize retrieved chunks before passing to LLM. Use long-context models when needed.

### FastAPI & System Design

**Q: How do you design a RAG API?**
> REST endpoints: POST /upload (ingest), POST /ask (query), GET /health (status). Use Pydantic models for validation. Async for I/O-bound operations. Separate ingestion and query pipelines.

**Q: How do you handle concurrent uploads?**
> Use async endpoints. Lock FAISS index during writes. Consider message queues (Celery) for heavy processing. Process uploads in background workers.

**Q: How would you scale this system?**
> Separate ingestion and query services. Use a managed vector DB (Pinecone). Add Redis caching. Use load balancers. Containerize with Docker/Kubernetes.

---

## 21. Glossary

| Term | Definition |
|---|---|
| **RAG** | Retrieval-Augmented Generation — combining search with LLM generation |
| **Embedding** | A dense vector representing the semantic meaning of text |
| **Vector** | A list of floating-point numbers (e.g., 384 dimensions) |
| **FAISS** | Facebook AI Similarity Search library |
| **Chunk** | A piece of a document split for embedding |
| **Cosine Similarity** | Measure of angle between vectors (semantic similarity) |
| **Top-K** | Retrieving the K most similar results |
| **Context Window** | Maximum tokens an LLM can process |
| **Hallucination** | LLM generating plausible but incorrect information |
| **Grounding** | Connecting LLM output to verifiable sources |
| **Tokenization** | Splitting text into tokens for LLM processing |
| **Temperature** | Controls randomness in LLM output |
| **Metadata** | Extra information attached to chunks (source, page) |
| **Pydantic** | Python library for data validation using type hints |
| **ASGI** | Async Server Gateway Interface (FastAPI uses this) |
| **Uvicorn** | ASGI server that runs FastAPI |
| **LangChain** | Framework for building LLM-powered applications |
| **Sentence-Transformers** | Library for computing sentence embeddings |
| **IndexFlatIP** | FAISS index type using Inner Product (cosine similarity) |
| **Overlap** | Shared characters between adjacent chunks |

---

## 22. Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | — | NVIDIA API key for Llama access |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | HuggingFace model for embeddings |
| `LLM_MODEL_NAME` | `meta/llama-3.1-8b-instruct` | NVIDIA LLM model |
| `FAISS_INDEX_PATH` | `indexes/faiss_index` | Where to save/load FAISS index |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `API_HOST` | `0.0.0.0` | Server bind address |
| `API_PORT` | `8000` | Server port |

---

*This document covers all 15 phases of the AI-Powered RAG Document QA System. Each phase includes architecture, code, design rationale, alternatives, interview questions, and common mistakes.*

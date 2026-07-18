import shutil

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from config import settings
from src.api.schemas import (
    AskRequest,
    AskResponse,
    CitationModel,
    ErrorResponse,
    HealthResponse,
    SourceChunk,
    UploadResponse,
)
from src.citations.citations import CitationResult
from src.chain.rag_chain import rag_chain
from src.embeddings.embedder import embedding_service
from src.embeddings.cache import embedding_cache
from src.errors.exceptions import (
    EmbeddingError,
    InvalidInputError,
    LLMServiceError,
    NoDocumentsError,
    PDFProcessingError,
)
from src.errors.logging import get_logger
from src.errors.timing import StepTimer
from src.ingestion.chunker import chunk_documents
from src.ingestion.pdf_loader import load_pdf
from src.memory.conversation import conversation_manager
from src.retrieval.retriever import retriever
from src.vectorstore.faiss_store import vector_store

logger = get_logger("api")

router = APIRouter()


@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF document for ingestion."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    logger.info(f"Uploading: {file.filename}")
    timer = StepTimer("upload")

    file_path = settings.data_dir / file.filename
    try:
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    timer.step("save_file")

    try:
        documents = load_pdf(file_path)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"PDF processing failed: {e}")
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {e}")

    if not documents:
        raise HTTPException(status_code=400, detail="No text could be extracted from the PDF")
    timer.step("load_pdf")

    try:
        chunks = chunk_documents(documents)
        texts = [c.page_content for c in chunks]
        embeddings = embedding_service.embed_documents(texts)
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {e}")
    timer.step("embed")

    try:
        if vector_store.index is None:
            vector_store.create_index(chunks, embeddings)
        else:
            vector_store.index.add(np.array(embeddings, dtype=np.float32))
            vector_store.chunks.extend(chunks)
    except Exception as e:
        logger.error(f"Index creation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Vector index failed: {e}")
    timer.step("index")

    logger.info(f"Indexed: {file.filename} ({len(documents)} pages, {len(chunks)} chunks)")
    return UploadResponse(
        message="Document uploaded and indexed successfully",
        filename=file.filename,
        num_pages=len(documents),
        num_chunks=len(chunks),
    )


@router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Ask a question about uploaded documents."""
    if not request.question or not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if vector_store.index is None or vector_store.size == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents uploaded. Please upload a PDF first.",
        )

    logger.info(f"Question: {request.question[:80]}")

    try:
        response = rag_chain.invoke(
            request.question, request.top_k, request.conversation_id
        )
    except LLMServiceError as e:
        logger.error(f"LLM error: {e}")
        raise HTTPException(status_code=503, detail=f"AI service error: {e}")
    except Exception as e:
        logger.error(f"RAG pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")

    retrieved_chunks = retriever.retrieve(request.question, request.top_k)
    citation_result = CitationResult.from_chunks(retrieved_chunks)

    return AskResponse(
        answer=response.answer,
        sources=[SourceChunk(**s) for s in response.sources],
        citations=[CitationModel(**c) for c in citation_result.format_for_api()],
        unique_sources=citation_result.unique_sources,
        question=response.question,
        num_chunks_used=response.num_chunks_used,
        conversation_id=response.conversation_id,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health and status."""
    return HealthResponse(
        status="healthy",
        model=settings.llm_model_name,
        embedding_model=settings.embedding_model_name,
        index_size=vector_store.size,
        embedding_cache=embedding_cache.stats,
    )


@router.get("/history/{conversation_id}")
async def get_history(conversation_id: str):
    """Get conversation history."""
    if not conversation_manager.exists(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "conversation_id": conversation_id,
        "messages": conversation_manager.get_history(conversation_id),
    }

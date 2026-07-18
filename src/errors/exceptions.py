class RAGException(Exception):
    """Base exception for the RAG system."""

    def __init__(self, message: str = "An error occurred in the RAG system"):
        self.message = message
        super().__init__(self.message)


class PDFProcessingError(RAGException):
    """Raised when PDF processing fails."""

    def __init__(self, filename: str, detail: str = ""):
        self.filename = filename
        msg = f"Failed to process PDF '{filename}'"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class EmbeddingError(RAGException):
    """Raised when embedding generation fails."""

    def __init__(self, detail: str = ""):
        msg = "Failed to generate embeddings"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class VectorStoreError(RAGException):
    """Raised when FAISS index operations fail."""

    def __init__(self, operation: str, detail: str = ""):
        self.operation = operation
        msg = f"Vector store error during '{operation}'"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class RetrievalError(RAGException):
    """Raised when retrieval fails."""

    def __init__(self, detail: str = ""):
        msg = "Failed to retrieve documents"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class LLMServiceError(RAGException):
    """Raised when the LLM API call fails."""

    def __init__(self, detail: str = ""):
        msg = "LLM service error"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


class NoDocumentsError(RAGException):
    """Raised when no documents have been uploaded."""

    def __init__(self):
        super().__init__("No documents uploaded. Please upload a PDF first.")


class InvalidInputError(RAGException):
    """Raised when user input is invalid."""

    def __init__(self, detail: str = ""):
        msg = "Invalid input"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)

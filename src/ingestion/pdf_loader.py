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

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the file is not a PDF.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if not file_path.suffix.lower() == ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {file_path.suffix}")

    reader = PdfReader(str(file_path))
    documents = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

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
    all_documents: List[Document] = []

    for file_path in file_paths:
        docs = load_pdf(file_path)
        all_documents.extend(docs)

    return all_documents

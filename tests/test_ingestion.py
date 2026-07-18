import os
import pytest
from pathlib import Path
from langchain_core.documents import Document

from src.ingestion.pdf_loader import load_pdf, load_pdfs


@pytest.fixture
def sample_pdf():
    return "data/sample_report.pdf"


class TestLoadPDF:
    def test_returns_list_of_documents(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        assert isinstance(docs, list)
        assert len(docs) > 0
        assert all(isinstance(d, Document) for d in docs)

    def test_metadata_has_source(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        for doc in docs:
            assert "source" in doc.metadata
            assert doc.metadata["source"] == "sample_report.pdf"

    def test_metadata_has_page(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        for doc in docs:
            assert "page" in doc.metadata
            assert isinstance(doc.metadata["page"], int)

    def test_metadata_has_total_pages(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        for doc in docs:
            assert "total_pages" in doc.metadata

    def test_page_content_is_string(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        for doc in docs:
            assert isinstance(doc.page_content, str)
            assert len(doc.page_content) > 0

    def test_no_empty_pages(self, sample_pdf):
        docs = load_pdf(sample_pdf)
        for doc in docs:
            assert doc.page_content.strip() != ""

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_pdf("nonexistent.pdf")

    def test_not_pdf_raises(self):
        with pytest.raises(ValueError):
            load_pdf("config.py")


class TestLoadPDFs:
    def test_load_multiple(self, sample_pdf):
        docs = load_pdfs([sample_pdf])
        assert len(docs) >= 1

    def test_empty_list(self):
        docs = load_pdfs([])
        assert docs == []

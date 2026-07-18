from dataclasses import dataclass, field
from typing import List

from src.retrieval.retriever import RetrievedChunk


@dataclass
class Citation:
    """A single source citation."""

    citation_id: str
    source: str
    page: int
    snippet: str
    relevance_score: float
    full_text: str

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "source": self.source,
            "page": self.page,
            "snippet": self.snippet,
            "relevance_score": self.relevance_score,
        }


@dataclass
class CitationResult:
    """Collection of citations with helper methods."""

    citations: List[Citation] = field(default_factory=list)

    @classmethod
    def from_chunks(cls, chunks: List[RetrievedChunk], max_snippet_len: int = 200) -> "CitationResult":
        """
        Build citations from retrieved chunks.

        Args:
            chunks: List of RetrievedChunk from the retriever.
            max_snippet_len: Max characters for the snippet preview.

        Returns:
            CitationResult with numbered citations.
        """
        citations = []
        for i, chunk in enumerate(chunks, start=1):
            snippet = chunk.text[:max_snippet_len]
            if len(chunk.text) > max_snippet_len:
                snippet += "..."

            citations.append(
                Citation(
                    citation_id=f"[{i}]",
                    source=chunk.source,
                    page=chunk.page,
                    snippet=snippet,
                    relevance_score=round(chunk.score, 3),
                    full_text=chunk.text,
                )
            )

        return cls(citations=citations)

    def format_for_answer(self) -> str:
        """Format citations as a readable footer for the answer."""
        if not self.citations:
            return ""

        lines = ["\n\nSources:"]
        for c in self.citations:
            lines.append(f"  {c.citation_id} {c.source}, Page {c.page} (score: {c.relevance_score})")
        return "\n".join(lines)

    def format_for_api(self) -> List[dict]:
        """Format citations as API response dicts."""
        return [c.to_dict() for c in self.citations]

    @property
    def unique_sources(self) -> List[str]:
        """List of unique source document names."""
        return list(dict.fromkeys(c.source for c in self.citations))

    def filter_by_source(self, source: str) -> List[Citation]:
        """Get citations from a specific source document."""
        return [c for c in self.citations if c.source == source]

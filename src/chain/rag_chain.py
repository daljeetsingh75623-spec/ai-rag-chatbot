from dataclasses import dataclass, field
from typing import List

from src.chain.prompts import build_prompt
from src.errors.logging import get_logger
from src.errors.timing import StepTimer
from src.llm.nvidia_llm import nvidia_llm
from src.memory.conversation import conversation_manager
from src.retrieval.retriever import retriever, RetrievedChunk

logger = get_logger("rag_chain")


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline."""

    answer: str
    sources: List[dict] = field(default_factory=list)
    question: str = ""
    num_chunks_used: int = 0
    conversation_id: str = ""


class RAGChain:
    """Orchestrates the full RAG pipeline: retrieve -> prompt -> generate."""

    def __init__(self):
        self.retriever = retriever
        self.llm = nvidia_llm
        self.memory = conversation_manager

    def invoke(
        self,
        question: str,
        top_k: int = 5,
        conversation_id: str | None = None,
    ) -> RAGResponse:
        """
        Run the full RAG pipeline with optional conversation history.

        Args:
            question: User's question.
            top_k: Number of chunks to retrieve.
            conversation_id: Optional conversation ID for history.

        Returns:
            RAGResponse with answer, sources, and conversation_id.
        """
        timer = StepTimer("rag_pipeline")

        # Create or use existing conversation
        if conversation_id and self.memory.exists(conversation_id):
            conv_id = conversation_id
        else:
            conv_id = self.memory.create_conversation()

        # Get chat history
        chat_history = self.memory.get_history_as_text(conv_id)
        timer.step("history_lookup")

        # Retrieve relevant chunks
        chunks = self.retriever.retrieve(question, top_k)
        context = self.retriever.retrieve_context(question, top_k)
        timer.step("retrieval")

        # Build prompt with history
        prompt = build_prompt(question, context, chat_history)
        timer.step("prompt_build")

        # Generate answer
        answer = self.llm.generate(
            system_prompt=prompt["system_prompt"],
            user_prompt=prompt["user_prompt"],
        )
        timer.step("llm_generate")

        # Save to conversation history
        self.memory.add_message(conv_id, "user", question)
        self.memory.add_message(conv_id, "assistant", answer)

        # Format sources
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
            conversation_id=conv_id,
        )


rag_chain = RAGChain()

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

CONTEXT_WITH_HISTORY_TEMPLATE = """Context from uploaded documents:
{context}

Conversation history:
{chat_history}

Question: {question}

Please provide a clear, concise answer based on the context above. Cite your sources."""


def build_prompt(question: str, context: str, chat_history: str = "") -> dict:
    """
    Build the prompt for the LLM.

    Args:
        question: User's question.
        context: Retrieved context from documents.
        chat_history: Optional conversation history string.

    Returns:
        Dict with system_prompt and user_prompt keys.
    """
    if chat_history:
        user_prompt = CONTEXT_WITH_HISTORY_TEMPLATE.format(
            context=context, chat_history=chat_history, question=question
        )
    else:
        user_prompt = CONTEXT_TEMPLATE.format(context=context, question=question)

    return {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
    }

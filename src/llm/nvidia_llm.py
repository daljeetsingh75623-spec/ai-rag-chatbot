from langchain_core.messages import HumanMessage, SystemMessage
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from config import settings
from src.errors.exceptions import LLMServiceError
from src.errors.logging import get_logger

logger = get_logger("llm")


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

        Raises:
            LLMServiceError: If the API call fails.
        """
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        llm = self.llm
        if temperature is not None or max_tokens is not None:
            kwargs = {
                "model": settings.llm_model_name,
                "api_key": settings.nvidia_api_key,
            }
            if temperature is not None:
                kwargs["temperature"] = temperature
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            llm = ChatNVIDIA(**kwargs)

        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"NVIDIA API call failed: {e}")
            raise LLMServiceError(str(e)) from e


nvidia_llm = NVIDIAChatLLM()

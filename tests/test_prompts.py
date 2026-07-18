import pytest
from src.chain.prompts import build_prompt, SYSTEM_PROMPT, CONTEXT_TEMPLATE


class TestBuildPrompt:
    def test_returns_dict_with_keys(self):
        prompt = build_prompt("question", "context")
        assert "system_prompt" in prompt
        assert "user_prompt" in prompt

    def test_context_injected(self):
        ctx = "[Source: test.pdf, Page 1] Revenue was $5M."
        prompt = build_prompt("What was revenue?", ctx)
        assert ctx in prompt["user_prompt"]

    def test_question_injected(self):
        q = "How many employees?"
        prompt = build_prompt(q, "context")
        assert q in prompt["user_prompt"]

    def test_system_prompt_is_constant(self):
        assert "ONLY" in SYSTEM_PROMPT
        assert "cite" in SYSTEM_PROMPT.lower()

    def test_empty_context(self):
        prompt = build_prompt("test", "")
        assert "test" in prompt["user_prompt"]

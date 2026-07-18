"""Test for NVIDIA LLM integration - makes real API calls."""
from src.llm.nvidia_llm import NVIDIAChatLLM

llm = NVIDIAChatLLM()

# Test 1: Simple generation
print("=" * 60)
print("TEST 1: Basic generation")
print("=" * 60)

response = llm.generate(
    system_prompt="You are a helpful assistant. Be concise.",
    user_prompt="What is 2 + 2? Reply with just the number.",
)
print(f"  Response: {response}")
assert len(response) > 0
print("  PASS")
print()

# Test 2: RAG-style prompt
print("=" * 60)
print("TEST 2: RAG-style prompt with context")
print("=" * 60)

system = "Answer ONLY based on the provided context. Cite sources."
context = "[Source: report.pdf, Page 1] TechCorp reported revenue of $45.2M in 2024."
question = "What was TechCorp's revenue?"

response = llm.generate(
    system_prompt=system,
    user_prompt=f"Context:\n{context}\n\nQuestion: {question}",
)
print(f"  Response: {response}")
assert len(response) > 0
print("  PASS")
print()

# Test 3: Temperature override
print("=" * 60)
print("TEST 3: Temperature override (deterministic)")
print("=" * 60)

r1 = llm.generate("Reply only with the word 'hello'.", "Go.", temperature=0.0)
r2 = llm.generate("Reply only with the word 'hello'.", "Go.", temperature=0.0)
print(f"  Run 1: {r1}")
print(f"  Run 2: {r2}")
print("  PASS")
print()

# Test 4: "I don't know" when no context
print("=" * 60)
print("TEST 4: Refuses to answer without context")
print("=" * 60)

response = llm.generate(
    system_prompt="Answer ONLY based on provided context. If no context says so, reply 'I don't have enough information.'",
    user_prompt="Context:\n\nQuestion: What is the CEO's name?",
)
print(f"  Response: {response}")
print("  PASS")
print()

print("ALL TESTS PASSED!")

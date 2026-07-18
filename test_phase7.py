"""Test for prompt construction."""
from src.chain.prompts import build_prompt, SYSTEM_PROMPT, CONTEXT_TEMPLATE

# Test 1: build_prompt returns correct structure
print("=" * 60)
print("TEST 1: build_prompt returns dict with correct keys")
print("=" * 60)

question = "What was the revenue?"
context = "[Source: report.pdf, Page 1] Revenue was $5M in Q3."
prompt = build_prompt(question, context)

assert "system_prompt" in prompt
assert "user_prompt" in prompt
assert prompt["system_prompt"] == SYSTEM_PROMPT
print("  Keys: system_prompt, user_prompt")
print("  PASS")
print()

# Test 2: Context is injected into user prompt
print("=" * 60)
print("TEST 2: Context and question injected into template")
print("=" * 60)

assert context in prompt["user_prompt"]
assert question in prompt["user_prompt"]
print("  Context found in user_prompt: YES")
print("  Question found in user_prompt: YES")
print("  PASS")
print()

# Test 3: System prompt contains key rules
print("=" * 60)
print("TEST 3: System prompt contains guardrails")
print("=" * 60)

rules = [
    "ONLY based on the provided context",
    "cite your sources",
    "document name and page number",
    "do not make up",
]
for rule in rules:
    assert rule.lower() in SYSTEM_PROMPT.lower(), f"Missing rule: {rule}"
    print(f"  Found: '{rule}'")
print("  PASS")
print()

# Test 4: Prompt with empty context
print("=" * 60)
print("TEST 4: Works with empty context")
print("=" * 60)

prompt = build_prompt("test", "")
assert "test" in prompt["user_prompt"]
assert "Context from uploaded documents:" in prompt["user_prompt"]
print("  Empty context handled correctly")
print("  PASS")
print()

# Test 5: User prompt is human-readable
print("=" * 60)
print("TEST 5: User prompt preview")
print("=" * 60)

print(prompt["user_prompt"][:400])
print("...")
print("  PASS")
print()

print("ALL TESTS PASSED!")

"""Test for conversation memory - unit tests + integration."""
from src.memory.conversation import ConversationManager

# --- Unit Tests ---
print("=" * 60)
print("UNIT TESTS: ConversationManager")
print("=" * 60)

mgr = ConversationManager(max_history=5)

# Test 1: Create conversation
print("\nTEST 1: Create conversation")
conv_id = mgr.create_conversation()
assert conv_id
assert mgr.exists(conv_id)
print(f"  Created: {conv_id[:8]}...")
print("  PASS")

# Test 2: Add messages
print("\nTEST 2: Add messages")
mgr.add_message(conv_id, "user", "What was the revenue?")
mgr.add_message(conv_id, "assistant", "Revenue was $45.2M.")
history = mgr.get_history(conv_id)
assert len(history) == 2
assert history[0]["role"] == "user"
assert history[1]["role"] == "assistant"
print(f"  Messages: {len(history)}")
print("  PASS")

# Test 3: History as text
print("\nTEST 3: get_history_as_text")
text = mgr.get_history_as_text(conv_id)
assert "User: What was the revenue?" in text
assert "Assistant: Revenue was $45.2M." in text
print(f"  Text:\n{text}")
print("  PASS")

# Test 4: Max history trim
print("\nTEST 4: Max history trimming (max=5)")
for i in range(10):
    mgr.add_message(conv_id, "user", f"question {i}")
    mgr.add_message(conv_id, "assistant", f"answer {i}")
history = mgr.get_history(conv_id)
assert len(history) <= 10  # 2 original + 8 from loop (trimmed from 22)
print(f"  History length: {len(history)} (max 10)")
print("  PASS")

# Test 5: Non-existent conversation
print("\nTEST 5: Non-existent conversation")
assert not mgr.exists("fake-id")
assert mgr.get_history("fake-id") == []
assert mgr.get_history_as_text("fake-id") == ""
print("  Returns empty for unknown ID")
print("  PASS")

# Test 6: Clear history
print("\nTEST 6: Clear history")
mgr.clear_history(conv_id)
assert not mgr.exists(conv_id)
print("  Conversation removed")
print("  PASS")

# --- Integration Test with RAG Chain ---
print("\n" + "=" * 60)
print("INTEGRATION: RAG Chain with conversation memory")
print("=" * 60)

from src.ingestion.pdf_loader import load_pdf
from src.ingestion.chunker import chunk_documents
from src.embeddings.embedder import embedding_service
from src.vectorstore.faiss_store import FAISSVectorStore
from src.retrieval.retriever import Retriever
from src.chain.rag_chain import RAGChain

# Build index
docs = load_pdf("data/sample_report.pdf")
chunks = chunk_documents(docs)
texts = [c.page_content for c in chunks]
embeddings = embedding_service.embed_documents(texts)

store = FAISSVectorStore()
store.create_index(chunks, embeddings)

ret = Retriever()
ret.vector_store = store

chain = RAGChain()
chain.retriever = ret

# Test 7: First question creates conversation
print("\nTEST 7: First question creates conversation")
r1 = chain.invoke("What was the revenue?")
conv_id = r1.conversation_id
assert conv_id
print(f"  conversation_id: {conv_id[:8]}...")
print(f"  Answer: {r1.answer[:80]}...")
print("  PASS")

# Test 8: Follow-up in same conversation
print("\nTEST 8: Follow-up question in same conversation")
r2 = chain.invoke("How about employees?", conversation_id=conv_id)
assert r2.conversation_id == conv_id
print(f"  Same conversation: {r2.conversation_id == conv_id}")
print(f"  Answer: {r2.answer[:80]}...")
print("  PASS")

# Test 9: History endpoint would work
print("\nTEST 9: Conversation history stored")
from src.memory.conversation import conversation_manager
history = conversation_manager.get_history(conv_id)
assert len(history) >= 4  # 2 from first Q + 2 from second Q
print(f"  Messages in history: {len(history)}")
print("  PASS")

# Test 10: New conversation without ID
print("\nTEST 10: New conversation without ID")
r3 = chain.invoke("What is 2+2?")
assert r3.conversation_id != conv_id
print(f"  New conversation: {r3.conversation_id[:8]}...")
print("  PASS")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)

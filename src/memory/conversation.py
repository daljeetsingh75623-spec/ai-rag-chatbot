import uuid
from datetime import datetime
from typing import Dict, List, Optional


class ConversationManager:
    """In-memory conversation history manager."""

    def __init__(self, max_history: int = 10):
        self.conversations: Dict[str, List[dict]] = {}
        self.max_history = max_history

    def create_conversation(self) -> str:
        """Create a new conversation and return its ID."""
        conv_id = str(uuid.uuid4())
        self.conversations[conv_id] = []
        return conv_id

    def add_message(self, conversation_id: str, role: str, content: str):
        """Add a message to the conversation history."""
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []

        self.conversations[conversation_id].append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        })

        if len(self.conversations[conversation_id]) > self.max_history:
            self.conversations[conversation_id] = \
                self.conversations[conversation_id][-self.max_history:]

    def get_history(self, conversation_id: str) -> List[dict]:
        """Get full conversation history."""
        return self.conversations.get(conversation_id, [])

    def get_history_as_text(self, conversation_id: str) -> str:
        """Get conversation history formatted as text for the LLM."""
        messages = self.get_history(conversation_id)
        lines = []
        for msg in messages:
            prefix = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{prefix}: {msg['content']}")
        return "\n".join(lines)

    def clear_history(self, conversation_id: str):
        """Clear a conversation's history."""
        self.conversations.pop(conversation_id, None)

    def exists(self, conversation_id: str) -> bool:
        """Check if a conversation exists."""
        return conversation_id in self.conversations


conversation_manager = ConversationManager()

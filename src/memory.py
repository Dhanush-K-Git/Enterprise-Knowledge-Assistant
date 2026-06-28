from typing import List, Dict, Any
from datetime import datetime


class ConversationMemory:
    """
    Manages conversation history for multi-turn conversations.
    Keeps track of questions and answers so Claude has context
    for follow-up questions.
    """

    def __init__(self, max_history: int = 10):
        """
        max_history: maximum number of exchanges to remember.
        Older messages are dropped to avoid exceeding context limits.
        """
        self.history: List[Dict[str, Any]] = []
        self.max_history = max_history
        self.session_start = datetime.now().isoformat()

    def add_exchange(self, question: str, answer: str):
        """Add a question-answer pair to memory."""
        self.history.append({
            "role": "user",
            "content": question,
            "timestamp": datetime.now().isoformat()
        })
        self.history.append({
            "role": "assistant",
            "content": answer,
            "timestamp": datetime.now().isoformat()
        })

        # Keep only the last max_history exchanges
        # Each exchange = 2 messages (user + assistant)
        max_messages = self.max_history * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def get_history(self) -> List[Dict[str, str]]:
        """
        Return history in the format Claude expects.
        Only role and content — no timestamps.
        """
        return [
            {"role": msg["role"], "content": msg["content"]}
            for msg in self.history
        ]

    def get_history_display(self) -> List[Dict[str, Any]]:
        """Return full history including timestamps for UI display."""
        return self.history

    def clear(self):
        """Clear all conversation history."""
        self.history = []
        self.session_start = datetime.now().isoformat()

    def is_empty(self) -> bool:
        """Check if there is any conversation history."""
        return len(self.history) == 0

    def summary(self) -> Dict[str, Any]:
        """Return a summary of the current session."""
        return {
            "session_start": self.session_start,
            "total_exchanges": len(self.history) // 2,
            "messages_in_memory": len(self.history)
        }


# ── Global session memory (used by Streamlit) ─────────────────────────────────
_memory_store: Dict[str, ConversationMemory] = {}

def get_memory(session_id: str = "default") -> ConversationMemory:
    """Get or create memory for a session."""
    if session_id not in _memory_store:
        _memory_store[session_id] = ConversationMemory()
    return _memory_store[session_id]

def clear_memory(session_id: str = "default"):
    """Clear memory for a session."""
    if session_id in _memory_store:
        _memory_store[session_id].clear()
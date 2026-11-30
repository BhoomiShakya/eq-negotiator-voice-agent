"""In-memory conversation state. One Session = one negotiation."""
from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

MAX_SESSIONS = 200


@dataclass
class Session:
    id: str
    client_emotions: list[str] = field(default_factory=list)
    agent_emotions: list[str] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # {"role", "content"} pairs for the LLM
    hmm_enabled: bool = True

    @property
    def last_agent_emotion(self) -> str:
        return self.agent_emotions[-1] if self.agent_emotions else "neutral"

    def record(self, client_text: str, client_emotion: str, agent_text: str, agent_emotion: str) -> int:
        self.client_emotions.append(client_emotion)
        self.agent_emotions.append(agent_emotion)
        self.messages.append({"role": "user", "content": client_text})
        self.messages.append({"role": "assistant", "content": agent_text})
        return len(self.client_emotions)


class SessionStore:
    """Tiny LRU so a long-running dev server cannot grow without bound."""

    def __init__(self, capacity: int = MAX_SESSIONS) -> None:
        self._capacity = capacity
        self._items: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, session_id: str) -> Session:
        with self._lock:
            session = self._items.get(session_id)
            if session is None:
                session = Session(id=session_id)
                self._items[session_id] = session
                while len(self._items) > self._capacity:
                    self._items.popitem(last=False)
            else:
                self._items.move_to_end(session_id)
            return session

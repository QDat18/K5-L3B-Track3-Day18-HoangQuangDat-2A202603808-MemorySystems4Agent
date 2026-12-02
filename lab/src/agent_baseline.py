from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import answer_from_facts, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent `User.md`."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Return the agent response and token accounting."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_offline(thread_id=thread_id, message=message)
        return self._reply_offline(thread_id=thread_id, message=message)

    def token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.token_usage if state is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        state = self.sessions.get(thread_id)
        return state.prompt_tokens_processed if state is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic offline reply using only within-thread history."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                facts.update(extract_profile_updates(msg["content"]))

        response_text = answer_from_facts(
            message,
            facts,
            ack_text="Mình đã ghi nhận thông tin trong phiên trò chuyện này.",
            unknown_text="Mình chưa có thông tin đó trong phiên trò chuyện này.",
        )
        session.messages.append({"role": "assistant", "content": response_text})

        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError

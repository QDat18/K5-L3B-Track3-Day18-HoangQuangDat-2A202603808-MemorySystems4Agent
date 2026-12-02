from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    PROFILE_FIELDS,
    UserProfileStore,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model

_PROFILE_LINE_RE = re.compile(r"^- ([a-zA-Z0-9_]+):\s*(.+)$")


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent with session, persistent `User.md`, and compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between offline mode and live mode."""

        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_offline(user_id=user_id, thread_id=thread_id, message=message)
        return self._reply_offline(user_id=user_id, thread_id=thread_id, message=message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _parse_profile_facts(self, profile_text: str) -> dict[str, str]:
        facts: dict[str, str] = {}
        for line in profile_text.splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if match:
                facts[match.group(1)] = match.group(2).strip()
        return facts

    def _persist_profile_updates(self, user_id: str, updates: dict[str, str]) -> None:
        if not updates:
            return
        current_text = self.profile_store.read_text(user_id)
        existing_facts = self._parse_profile_facts(current_text)

        if not current_text.strip():
            lines = ["# User Profile"]
            for key, value in updates.items():
                lines.append(f"- {key}: {value}")
            self.profile_store.write_text(user_id, "\n".join(lines) + "\n")
            return

        new_lines: list[str] = []
        for key, value in updates.items():
            if key in existing_facts:
                old_value = existing_facts[key]
                if old_value != value:
                    self.profile_store.edit_text(
                        user_id,
                        f"- {key}: {old_value}",
                        f"- {key}: {value}",
                    )
            else:
                new_lines.append(f"- {key}: {value}")

        if new_lines:
            latest_text = self.profile_store.read_text(user_id).rstrip("\n")
            self.profile_store.write_text(
                user_id,
                latest_text + "\n" + "\n".join(new_lines) + "\n",
            )

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Deterministic advanced path using profile + summary + recent messages."""

        updates = extract_profile_updates(message)
        self._persist_profile_updates(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)

        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Estimate context carried into one turn: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        total = estimate_tokens(profile_text) + estimate_tokens(str(ctx["summary"]))
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Return a deterministic answer using persisted profile and thread memory."""

        ctx = self.compact_memory.context(thread_id)
        facts: dict[str, str] = {}

        # 1. Thread-level recent user messages
        for msg in ctx["messages"]:  # type: ignore[union-attr]
            if msg.get("role") == "user":
                facts.update(extract_profile_updates(msg.get("content", "")))

        # 2. Persistent User.md overrides/augments with latest saved facts
        profile_text = self.profile_store.read_text(user_id)
        facts.update(self._parse_profile_facts(profile_text))

        return answer_from_facts(
            message,
            facts,
            ack_text="Mình đã ghi nhận và lưu thông tin vào hồ sơ.",
            unknown_text="Mình chưa thấy thông tin đó trong hồ sơ của bạn.",
        )

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError

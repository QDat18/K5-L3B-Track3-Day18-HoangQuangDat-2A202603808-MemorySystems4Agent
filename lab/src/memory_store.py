from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_NOISE_PATTERNS = (
    "chỉ là câu đùa",
    "nói đùa",
    "đùa thôi",
    "chỉ là nơi đi họp",
    "nơi đi họp",
    "chỉ đi họp",
    "đi công tác",
    "công tác",
    "chỉ ghé qua",
    "ghé qua",
    "đi du lịch",
    "du lịch",
    "hội thảo",
    "sự kiện",
    "vài ngày",
    "tạm thời",
    "cuối tuần",
)

_NEGATION_PATTERNS = (
    "không còn ở",
    "không sống ở",
    "không ở đó",
    "không phải là",
    "không phải nghề",
    "không làm",
    "đã nghỉ",
)

_QUESTION_PHRASES = (
    "phải không",
    "có phải",
    "tên gì",
    "làm gì",
    "làm nghề gì",
    "ở đâu",
    "là gì",
    "thế nào",
    "như thế nào",
    "bao nhiêu",
    "có biết",
    "nhớ không",
    "nhắc lại",
    "nhắc ngắn",
    "nhắc giúp",
    "hãy nhắc",
    "tóm tắt",
    "cho mình biết",
    "đâu mới là",
)

_LOCATION_CONTEXT_WORDS = (
    "ở",
    "sống",
    "chuyển sang",
    "chuyển về",
    "chuyển đến",
    "định cư",
    "tại",
    "quê",
    "nhà ở",
)

_NAME_RE = re.compile(
    r"(?i:(?:mình|tôi|tớ|em|anh|chị)\s+tên(?:\s+là)?\s+|tên\s+(?:của\s+)?(?:mình|tôi|tớ)\s+(?:là\s+)?)"
    r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,4})"
)
_PROFESSION_RE = re.compile(
    r"(?:(?:mình|tôi|tớ)\s+(?:hiện\s+)?(?:đang\s+)?(?:làm\s+(?:nghề\s+)?|là\s+)"
    r"|nghề(?:\s+nghiệp)?(?:\s+của\s+(?:mình|tôi|tớ))?\s+(?:vẫn\s+là|hiện\s+là|là)\s+"
    r"|công\s+việc(?:\s+hiện\s+tại)?\s+(?:là\s+)?)"
    r"([^\n,.!?]{2,50})",
    re.IGNORECASE,
)
_RESPONSE_STYLE_RE = re.compile(
    r"(?:(?:mình|tôi|tớ)\s+(?:muốn|thích|ưu\s+tiên)\s+(?:bạn\s+)?(?:trả\s+lời|giải\s+thích|phản\s+hồi)\s+"
    r"|(?:trả\s+lời|giải\s+thích|phong\s+cách\s+trả\s+lời|style\s+trả\s+lời)\s+(?:là\s+)?)"
    r"([^\n.!?]{2,60})",
    re.IGNORECASE,
)
_INTERESTS_RE = re.compile(
    r"(?:mình|tôi|tớ)\s+(?:rất\s+)?(?:quan\s+tâm(?:\s+đến)?|đang\s+tìm\s+hiểu(?:\s+về)?|hứng\s+thú\s+với|thích\s+nghiên\s+cứu(?:\s+về)?|tập\s+trung\s+(?:vào|làm)|chuyên\s+về)\s+"
    r"([^\n.!?]{2,80})",
    re.IGNORECASE,
)
_DRINK_RE = re.compile(
    r"(?:(?:đồ\s+uống|thức\s+uống)\s+(?:yêu\s+thích|ưa\s+thích|mình\s+thích)(?:\s+là)?\s+"
    r"|(?:mình|tôi|tớ)\s+(?:rất\s+)?thích\s+uống\s+)"
    r"([^\n.!?]{2,50})",
    re.IGNORECASE,
)
_DRINK_KEYWORD_RE = re.compile(
    r"(?:mình|tôi|tớ)\s+(?:rất\s+)?thích\s+"
    r"((?:cà\s+phê|trà\s+sữa|trà\s+đào|trà|matcha|espresso|latte|americano|bạc\s+xỉu|sinh\s+tố|nước\s+ép)[^\n,.!?]{0,35})",
    re.IGNORECASE,
)
_FOOD_RE = re.compile(
    r"(?:(?:món\s+ăn|đồ\s+ăn)\s+(?:yêu\s+thích|ưa\s+thích|mình\s+thích)(?:\s+là)?\s+"
    r"|(?:mình|tôi|tớ)\s+(?:rất\s+)?thích\s+ăn\s+)"
    r"([^\n.!?]{2,50})",
    re.IGNORECASE,
)
_FOOD_KEYWORD_RE = re.compile(
    r"(?:mình|tôi|tớ)\s+(?:rất\s+)?thích\s+"
    r"((?:phở|bún|cơm|bánh\s+mì|bánh|mì|lẩu|pizza|sushi|ramen|gỏi)[^\n,.!?]{0,35})",
    re.IGNORECASE,
)
_PET_RE = re.compile(
    r"(?:(?:mình|tôi|tớ)\s+(?:đang\s+)?nuôi\s+(?:một\s+(?:con|bé|chú)\s+)?([^\n,.!?]{2,40})"
    r"|(?:mình|tôi|tớ)\s+có\s+(?:một\s+(?:con|bé|chú)\s+)?((?:chó|mèo|cún|chim|cá|hamster|thỏ|rùa)[^\n,.!?]{0,40})"
    r"|thú\s+cưng(?:\s+của\s+(?:mình|tôi|tớ))?\s+(?:là|tên\s+là)\s+([^\n.!?]{2,50}))",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"\s*(?:;|,(?=\s*(?:giờ|hiện\s+tại|thực\s+ra|bây\s+giờ|mình|tôi|tớ|nghề|công\s+việc|tên|còn|nhưng|chứ|vẫn)\b)|\s+(?:chứ\s+không|nhưng\s+không)\s+)\s*",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically from stripped character length."""

    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` markdown profiles."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if any(bad in raw for bad in ("/", "\\", "..", "\x00")) or (len(raw) >= 2 and raw[1] == ":"):
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        safe = re.sub(r"[^a-zA-Z0-9._-]", "_", raw)
        if safe != raw or safe in {".", ".."}:
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            safe = f"{safe.strip('.') or 'user'}_{digest}"

        root_resolved = self.root_dir.resolve()
        profile_path = (self.root_dir / safe / "User.md").resolve()
        if not profile_path.is_relative_to(root_resolved):
            raise ValueError(f"Resolved path escapes root_dir for user_id: {user_id!r}")
        return profile_path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        updated = content.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size


def _is_question(sentence: str) -> bool:
    stripped = sentence.strip()
    if not stripped or stripped.endswith("?"):
        return True
    lowered = stripped.casefold()
    if any(phrase in lowered for phrase in _QUESTION_PHRASES):
        return True
    if re.search(r"\bcó\s+.+\s+không\b", lowered):
        return True
    return False


def _has_noise_or_negation(clause: str) -> bool:
    lowered = clause.casefold()
    return any(p in lowered for p in _NOISE_PATTERNS) or any(p in lowered for p in _NEGATION_PATTERNS)


def _clean_value(raw: str) -> str:
    return normalize_text(raw).strip(" .!?,;:\"'")


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable user profile facts from a raw user message."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip()]
        for clause in clauses:
            if _has_noise_or_negation(clause):
                continue

            lowered = clause.casefold()

            name_match = _NAME_RE.search(clause)
            if name_match:
                candidate = _clean_value(name_match.group(1))
                if candidate and candidate.casefold() not in {"ở", "tại", "làm"}:
                    updates["name"] = candidate

            locations = find_known_locations(clause)
            if locations and any(ctx in lowered for ctx in _LOCATION_CONTEXT_WORDS):
                updates["location"] = locations[-1][0]

            prof_match = _PROFESSION_RE.search(clause)
            if prof_match:
                candidate = _clean_value(prof_match.group(1))
                # Avoid misclassifying names, locations, or vague phrases as a profession
                if (
                    candidate
                    and not find_known_locations(candidate)
                    and updates.get("name", "").casefold() != candidate.casefold()
                    and not candidate.casefold().startswith(("ở ", "tại ", "tên ", "mới ", "cũ ", "vẫn "))
                    and "hiện tại" not in candidate.casefold()
                    and len(candidate.split()) <= 5
                ):
                    updates["profession"] = candidate

            style_match = _RESPONSE_STYLE_RE.search(clause)
            if style_match:
                candidate = _clean_value(style_match.group(1))
                if candidate:
                    updates["response_style"] = candidate

            interest_match = _INTERESTS_RE.search(clause)
            if interest_match:
                candidate = _clean_value(interest_match.group(1))
                if candidate:
                    updates["interests"] = candidate

            drink_match = _DRINK_RE.search(clause) or _DRINK_KEYWORD_RE.search(clause)
            if drink_match:
                candidate = _clean_value(drink_match.group(1))
                if candidate:
                    updates["favorite_drink"] = candidate

            food_match = _FOOD_RE.search(clause) or _FOOD_KEYWORD_RE.search(clause)
            if food_match:
                candidate = _clean_value(food_match.group(1))
                if candidate:
                    updates["favorite_food"] = candidate

            pet_match = _PET_RE.search(clause)
            if pet_match:
                candidate = _clean_value(pet_match.group(1) or pet_match.group(2) or pet_match.group(3) or "")
                if candidate:
                    updates["pet"] = candidate

    return updates


def _truncate_snippet(text: str, max_chars: int = 120) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact summary of older messages, preserving extracted facts."""

    if not messages:
        return ""

    fact_lines: list[str] = []
    seen_facts: set[str] = set()
    snippet_lines: list[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = normalize_text(msg.get("content", ""))
        if not content:
            continue

        if role == "user":
            facts = extract_profile_updates(content)
            for key, val in facts.items():
                label = PROFILE_FIELDS.get(key, key)
                line = f"- {label}: {val}"
                if line.casefold() not in seen_facts:
                    seen_facts.add(line.casefold())
                    fact_lines.append(line)

        snippet = f"- [{role}] {_truncate_snippet(content, max_chars=90)}"
        if snippet not in snippet_lines:
            snippet_lines.append(snippet)

    combined = fact_lines + snippet_lines
    if max_items > 0:
        # Always keep extracted fact lines first, then fill remaining slots with snippets
        if len(fact_lines) >= max_items:
            combined = fact_lines[:max_items]
        else:
            remaining = max_items - len(fact_lines)
            combined = fact_lines + snippet_lines[-remaining:]

    return "\n".join(combined)


@dataclass
class CompactMemoryManager:
    """Compact memory manager for long conversation threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
                "pinned_facts": {},
            }
        return self.state[thread_id]

    def _total_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        total = estimate_tokens(summary)
        for msg in messages:  # type: ignore[union-attr]
            total += estimate_tokens(msg.get("content", ""))
        return total

    def _compact_if_needed(self, thread_state: dict[str, object]) -> None:
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        if self._total_tokens(thread_state) <= self.threshold_tokens:
            return
        if len(messages) <= self.keep_messages:
            return

        if self.keep_messages > 0:
            older = messages[: -self.keep_messages]
            recent = messages[-self.keep_messages :]
        else:
            older = list(messages)
            recent = []

        if not older:
            return

        pinned: dict[str, str] = thread_state["pinned_facts"]  # type: ignore[assignment]
        for msg in older:
            if msg.get("role") == "user":
                pinned.update(extract_profile_updates(msg.get("content", "")))

        older_summary = summarize_messages(older, max_items=4)
        pinned_lines = [f"- {PROFILE_FIELDS.get(k, k)}: {v}" for k, v in pinned.items()]

        merged_parts: list[str] = []
        if pinned_lines:
            merged_parts.extend(pinned_lines)
        if older_summary:
            for line in older_summary.splitlines():
                if line not in merged_parts:
                    merged_parts.append(line)

        # Keep summary concise across repeated compactions
        max_summary_lines = max(6, len(pinned_lines) + 3)
        if len(merged_parts) > max_summary_lines:
            merged_parts = pinned_lines + merged_parts[len(pinned_lines) :][-3:]

        thread_state["summary"] = "\n".join(merged_parts)
        thread_state["messages"] = recent
        thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        self._compact_if_needed(thread_state)

    def context(self, thread_id: str) -> dict[str, object]:
        thread_state = self.state.get(thread_id)
        if thread_state is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread_state["messages"]],  # type: ignore[union-attr]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        thread_state = self.state.get(thread_id)
        if thread_state is None:
            return 0
        return int(thread_state["compactions"])


def is_recall_question(message: str) -> bool:
    """Return True if the message is asking a question rather than stating a fact."""

    lowered = (message or "").strip().casefold()
    if not lowered:
        return False
    if lowered.endswith("?"):
        return True
    question_markers = (
        "tên gì",
        "ở đâu",
        "làm nghề gì",
        "làm gì",
        "là gì",
        "thích gì",
        "món gì",
        "uống gì",
        "nuôi gì",
        "thú cưng",
        "phong cách",
        "style",
        "quan tâm",
        "nhớ không",
        "phải không",
        "nhắc lại",
    )
    return any(marker in lowered for marker in question_markers)


def answer_from_facts(
    message: str,
    facts: dict[str, str],
    ack_text: str = "Mình đã ghi nhận thông tin.",
    unknown_text: str = "Mình chưa có thông tin đó.",
) -> str:
    """Generate a deterministic response from extracted profile/thread facts."""

    if not is_recall_question(message):
        return ack_text
    if not facts:
        return unknown_text

    lowered = (message or "").casefold()
    matched_parts: list[str] = []

    if any(k in lowered for k in ("tên", "gọi là")) and "name" in facts:
        matched_parts.append(f"Tên: {facts['name']}")
    if any(k in lowered for k in ("ở đâu", "nơi ở", "sống", "thành phố", "địa điểm")) and "location" in facts:
        matched_parts.append(f"Nơi ở: {facts['location']}")
    if any(k in lowered for k in ("nghề", "công việc", "làm gì", "làm nghề")) and "profession" in facts:
        matched_parts.append(f"Nghề nghiệp: {facts['profession']}")
    if any(k in lowered for k in ("phong cách", "style", "trả lời", "cách giải thích")) and "response_style" in facts:
        matched_parts.append(f"Phong cách: {facts['response_style']}")
    if any(k in lowered for k in ("quan tâm", "kỹ thuật", "lĩnh vực", "chủ đề", "nghiên cứu")) and "interests" in facts:
        matched_parts.append(f"Quan tâm: {facts['interests']}")
    if any(k in lowered for k in ("uống", "đồ uống", "thức uống", "cà phê", "trà")) and "favorite_drink" in facts:
        matched_parts.append(f"Đồ uống yêu thích: {facts['favorite_drink']}")
    if any(k in lowered for k in ("ăn", "món")) and "favorite_food" in facts:
        matched_parts.append(f"Món ăn yêu thích: {facts['favorite_food']}")
    if any(k in lowered for k in ("thú cưng", "nuôi", "chó", "mèo", "con gì")) and "pet" in facts:
        matched_parts.append(f"Thú cưng: {facts['pet']}")

    if matched_parts:
        return "; ".join(matched_parts) + "."

    if any(k in lowered for k in ("biết gì", "nhớ gì", "thông tin gì", "hồ sơ", "tóm tắt")):
        return "; ".join(f"{PROFILE_FIELDS.get(k, k)}: {v}" for k, v in facts.items()) + "."

    return unknown_text


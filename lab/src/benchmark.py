from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("conversations"), list):
        return raw["conversations"]
    raise ValueError(f"Unsupported conversation dataset format in {path}")


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 0.0, 0.5, or 1.0 depending on how many expected facts appear."""

    if not expected:
        return 0.0
    normalized_answer = _norm(answer)
    hits = sum(1 for item in expected if item and _norm(item) in normalized_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Lightweight offline quality score in [0.0, 5.0].

    Formula: 4.0 * recall_points + 0.5 (non-empty >= 8 chars) + 0.5 (non-refusal).
    """

    stripped = (answer or "").strip()
    if not stripped:
        return 0.0

    recall = recall_points(stripped, expected)
    score = 4.0 * recall
    if len(stripped) >= 8:
        score += 0.5

    lowered = _norm(stripped)
    refusal_markers = ("không biết", "chưa có thông tin", "chưa thấy thông tin")
    if not any(marker in lowered for marker in refusal_markers):
        score += 0.5

    return round(min(5.0, max(0.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using fresh recall threads."""

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    before_bytes = sum(agent.memory_file_size(uid) for uid in users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        conv_id = str(conv.get("id", f"conv_{conv_idx}"))
        user_id = str(conv["user_id"])
        train_thread = f"{conv_id}::train::{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, q in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}::recall::{conv_idx}::{q_idx}"
            used_threads.append(recall_thread)
            question = str(q["question"])
            expected = [str(item) for item in q.get("expected_contains", [])]

            result = agent.reply(user_id, recall_thread, question)
            answer = str(result.get("response", ""))

            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    after_bytes = sum(agent.memory_file_size(uid) for uid in users)
    memory_growth_bytes = after_bytes - before_bytes

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a markdown table with required columns."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table = [
        [
            r.agent_name,
            r.agent_tokens_only,
            r.prompt_tokens_processed,
            f"{r.recall_score:.2f}",
            f"{r.response_quality:.2f}",
            r.memory_growth_bytes,
            r.compactions,
        ]
        for r in rows
    ]
    return tabulate(table, headers=headers, tablefmt="github")


def _run_suite(conversations: list[dict[str, Any]], base_config) -> list[BenchmarkRow]:
    rows: list[BenchmarkRow] = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        with tempfile.TemporaryDirectory() as tmp_dir:
            suite_config = replace(base_config, state_dir=Path(tmp_dir))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return rows


def main() -> None:
    """Run Standard and Long-Context Stress benchmark suites."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    standard_rows = _run_suite(standard, config)
    stress_rows = _run_suite(stress, config)

    print("## Standard Benchmark (10 conversations, 101 turns, 14 recall questions)")
    print(format_rows(standard_rows))
    print()
    print("## Long-Context Stress Benchmark (1 conversation, 16 turns, 3 recall questions)")
    print(format_rows(stress_rows))


if __name__ == "__main__":
    main()

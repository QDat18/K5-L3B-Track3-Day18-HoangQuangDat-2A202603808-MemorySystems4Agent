from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated config pointing `state_dir` into `tmp_path` with low compact threshold."""

    root = Path(__file__).resolve().parents[3]
    base = load_config(root)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` can be created, updated, and edited with user isolation."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_1") == ""
    assert store.file_size("user_1") == 0

    written = store.write_text("user_1", "# User Profile\n- location: Đà Nẵng\n")
    store.write_text("user_2", "# User Profile\n- location: Cần Thơ\n")

    assert written == store.path_for("user_1")
    assert store.edit_text("user_1", "- location: Đà Nẵng", "- location: Huế") is True
    assert store.edit_text("user_1", "- location: Sài Gòn", "- location: Hà Nội") is False

    assert "- location: Huế" in store.read_text("user_1")
    assert "- location: Cần Thơ" in store.read_text("user_2")
    assert store.file_size("user_1") == len(store.read_text("user_1").encode("utf-8"))


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction and preserve recent messages."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    for idx in range(12):
        agent.reply(
            "reader",
            "long_thread",
            f"Ghi chú dự án số {idx}: hệ thống cần theo dõi log và tối ưu bộ nhớ dài hạn. " * 4,
        )

    assert agent.compaction_count("long_thread") >= 1
    ctx = agent.compact_memory.context("long_thread")
    assert isinstance(ctx["summary"], str) and ctx["summary"].strip()
    assert len(ctx["messages"]) <= cfg.compact_keep_messages


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify AdvancedAgent recalls across new instances/threads while BaselineAgent forgets, and handles corrections."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("dat", "thread_1", "Mình tên là Quang Đạt. Mình đang sống ở Đà Nẵng.")
    base_same = baseline.reply("dat", "thread_1", "Mình tên gì và ở đâu?")["response"]
    base_new = baseline.reply("dat", "thread_2", "Mình tên gì và ở đâu?")["response"]

    assert "quang đạt" in _norm(base_same)
    assert "quang đạt" not in _norm(base_new)
    assert baseline.memory_file_size("dat") == 0

    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("dat", "thread_1", "Mình tên là Quang Đạt. Mình đang sống ở Đà Nẵng.")
    advanced.reply("dat", "thread_1", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    advanced.reply("dat", "thread_1", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    adv_new = restarted.reply("dat", "thread_new", "Mình tên gì và hiện tại đang ở đâu?")["response"]
    normed = _norm(adv_new)
    assert "quang đạt" in normed
    assert "huế" in normed
    assert "đà nẵng" not in normed
    assert "hà nội" not in normed


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt load of BaselineAgent vs AdvancedAgent on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(20):
        msg = f"Lượt {idx}: phân tích kiến trúc agent và quản lý ngữ cảnh cho hội thoại nhiều vòng. " * 5
        baseline.reply("bench_user", "stress_thread", msg)
        advanced.reply("bench_user", "stress_thread", msg)

    assert advanced.compaction_count("stress_thread") > 0
    assert baseline.compaction_count("stress_thread") == 0
    assert 0 < advanced.prompt_token_usage("stress_thread") < baseline.prompt_token_usage("stress_thread")

from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


from config import LabConfig
from model_provider import ProviderConfig

def make_config(tmp_path: Path) -> LabConfig:
    """Student TODO: build an isolated config for tests."""
    model_cfg = ProviderConfig(provider="openai", model_name="gpt-4o-mini", temperature=0.0)
    return LabConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        compact_threshold_tokens=25,
        compact_keep_messages=2,
        model=model_cfg,
        judge_model=model_cfg
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Student TODO: verify `User.md` can be created, updated, and edited."""
    from memory_store import UserProfileStore
    store = UserProfileStore(tmp_path / "profiles")
    user_id = "test_user"
    
    # Test write
    store.write_text(user_id, "# Profile\n- Name: Alice\n- Location: Paris")
    content = store.read_text(user_id)
    assert "Alice" in content
    assert "Paris" in content
    
    # Test edit
    store.edit_text(user_id, "Paris", "London")
    content_edited = store.read_text(user_id)
    assert "London" in content_edited
    assert "Paris" not in content_edited


def test_compact_trigger(tmp_path: Path) -> None:
    """Student TODO: verify long threads trigger compaction."""
    from memory_store import CompactMemoryManager
    # Threshold 20 characters/tokens, keep 2 messages
    manager = CompactMemoryManager(threshold_tokens=20, keep_messages=2)
    thread_id = "test_thread"
    
    manager.append(thread_id, "user", "Message one which is relatively long.")
    assert manager.compaction_count(thread_id) == 0
    
    manager.append(thread_id, "assistant", "Message two which is also long.")
    manager.append(thread_id, "user", "Message three that triggers compaction.")
    
    assert manager.compaction_count(thread_id) > 0
    ctx = manager.context(thread_id)
    assert len(ctx["messages"]) <= 2
    assert ctx["summary"] != ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Student TODO: verify advanced remembers across sessions and baseline does not."""
    config = make_config(tmp_path)
    
    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)
    
    user_id = "cross_user"
    thread_1 = "thread-1"
    thread_2 = "thread-2"
    
    # Session 1: User provides info
    baseline.reply(user_id, thread_1, "Tên mình là DũngCT và mình ở Huế.")
    advanced.reply(user_id, thread_1, "Tên mình là DũngCT và mình ở Huế.")
    
    # Session 2: Fresh thread
    res_baseline = baseline.reply(user_id, thread_2, "Mình tên gì?")
    res_advanced = advanced.reply(user_id, thread_2, "Mình tên gì?")
    
    assert "DũngCT" not in res_baseline["response"]
    assert "DũngCT" in res_advanced["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Student TODO: compare prompt load of baseline vs advanced on a long thread."""
    config = make_config(tmp_path)
    config.compact_threshold_tokens = 25
    config.compact_keep_messages = 2
    
    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)
    
    user_id = "test_load_user"
    thread_id = "long_thread"
    
    messages = [
        "Chào bạn, mình tên là DũngCT. Hôm nay mình bắt đầu ngày mới rất bận rộn.",
        "Mình thích chạy bộ lúc 6 giờ sáng và ngắm cảnh xung quanh bờ sông Hương thơ mộng.",
        "Mình hay uống cà phê sữa đá tự pha ở nhà để tỉnh táo hơn trước khi code.",
        "Mình đang làm MLOps engineer ở Huế cho một startup công nghệ về AI agent."
    ]
    
    for msg in messages:
        baseline.reply(user_id, thread_id, msg)
        advanced.reply(user_id, thread_id, msg)
        
    assert advanced.compaction_count(thread_id) > 0
    assert advanced.prompt_token_usage(thread_id) < baseline.prompt_token_usage(thread_id)

from pathlib import Path

from my_agent.core.compaction import (
    CompactionConfig,
    CompactionManager,
    estimate_size,
    micro_compact,
    snip_compact,
    tool_result_budget,
)
from my_agent.core.messages import ModelResponse
from my_agent.providers.fake import FakeProvider


def user_tool_result(tool_id: str, content: str) -> dict:
    return {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": content,
                "is_error": False,
            }
        ],
    }


def assistant_tool_use(tool_id: str, name: str = "read_file") -> dict:
    return {
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "id": tool_id,
                "name": name,
                "input": {"path": "README.md"},
            }
        ],
    }


def test_estimate_size_counts_message_text():
    messages = [{"role": "user", "content": "hello"}]

    assert estimate_size(messages) == len(str(messages))


def test_tool_result_budget_persists_large_output_and_keeps_tool_pair(tmp_path):
    config = CompactionConfig(
        transcript_dir=tmp_path,
        large_tool_result_chars=20,
    )
    long_output = "abcdef" * 10
    messages = [
        {"role": "user", "content": "before"},
        assistant_tool_use("toolu_1"),
        user_tool_result("toolu_1", long_output),
    ]

    compacted = tool_result_budget(messages, config)

    assert compacted[1] == messages[1]
    result_block = compacted[2]["content"][0]
    assert result_block["tool_use_id"] == "toolu_1"
    assert result_block["content"].startswith("[large tool output saved to ")
    saved_path = Path(result_block["content"].split("saved to ", 1)[1].rstrip("]"))
    assert saved_path.exists()
    assert saved_path.read_text(encoding="utf-8") == long_output


def test_tool_result_budget_sanitizes_persisted_filename(tmp_path):
    config = CompactionConfig(
        transcript_dir=tmp_path,
        large_tool_result_chars=5,
    )
    messages = [
        assistant_tool_use("../bad id"),
        user_tool_result("../bad id", "long output"),
    ]

    compacted = tool_result_budget(messages, config)

    result_text = compacted[1]["content"][0]["content"]
    assert ".." not in result_text
    assert "/" not in Path(result_text.rstrip("]").split("saved to ", 1)[1]).name


def test_snip_compact_keeps_first_and_recent_messages():
    messages = [{"role": "user", "content": f"message {index}"} for index in range(8)]
    config = CompactionConfig(snip_keep_first=2, snip_keep_recent=3)

    compacted = snip_compact(messages, config)

    assert compacted[0]["content"] == "message 0"
    assert compacted[1]["content"] == "message 1"
    assert compacted[2]["role"] == "user"
    assert "[snip compacted 3 older messages]" in compacted[2]["content"]
    assert [message["content"] for message in compacted[-3:]] == [
        "message 5",
        "message 6",
        "message 7",
    ]


def test_snip_compact_does_not_split_tool_use_from_result():
    messages = [
        {"role": "user", "content": "start"},
        assistant_tool_use("toolu_1"),
        user_tool_result("toolu_1", "result"),
        {"role": "user", "content": "end"},
    ]
    config = CompactionConfig(snip_keep_first=1, snip_keep_recent=1)

    compacted = snip_compact(messages, config)

    assert compacted[1] == messages[1]
    assert compacted[2] == messages[2]


def test_snip_compact_keeps_tool_pair_across_head_boundary():
    messages = [
        {"role": "user", "content": "start"},
        assistant_tool_use("toolu_1"),
        user_tool_result("toolu_1", "result"),
        {"role": "user", "content": "middle"},
        {"role": "user", "content": "tail"},
    ]
    config = CompactionConfig(snip_keep_first=2, snip_keep_recent=1)

    compacted = snip_compact(messages, config)

    assert compacted[1] == messages[1]
    assert compacted[2] == messages[2]


def test_snip_compact_keeps_tool_pair_across_tail_boundary():
    messages = [
        {"role": "user", "content": "start"},
        {"role": "user", "content": "middle"},
        assistant_tool_use("toolu_1"),
        user_tool_result("toolu_1", "result"),
        {"role": "user", "content": "tail"},
    ]
    config = CompactionConfig(snip_keep_first=1, snip_keep_recent=2)

    compacted = snip_compact(messages, config)

    assert compacted[-3] == messages[2]
    assert compacted[-2] == messages[3]


def test_micro_compact_replaces_old_tool_results_with_short_markers():
    messages = [
        assistant_tool_use("toolu_1"),
        user_tool_result("toolu_1", "first result"),
        assistant_tool_use("toolu_2"),
        user_tool_result("toolu_2", "second result"),
    ]
    config = CompactionConfig(micro_keep_recent_tool_results=1)

    compacted = micro_compact(messages, config)

    assert compacted[1]["content"][0]["content"] == "[tool result compacted]"
    assert compacted[3]["content"][0]["content"] == "second result"


def test_compact_history_writes_transcript_and_uses_summary_provider(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="summary text")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)
    messages = [{"role": "user", "content": "original task"}]

    compacted = manager.compact_history(messages, focus="current bug")

    assert compacted == [{"role": "user", "content": "[Compacted]\n\nsummary text"}]
    transcripts = list((tmp_path / ".transcripts").glob("*.jsonl"))
    assert len(transcripts) == 1
    assert "original task" in transcripts[0].read_text(encoding="utf-8")
    assert "current bug" in summary_provider.messages_seen[-1]["content"]


def test_compact_history_uses_empty_summary_placeholder(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)

    compacted = manager.compact_history([{"role": "user", "content": "hello"}])

    assert compacted == [{"role": "user", "content": "[Compacted]\n\n(empty summary)"}]


def test_preprocess_runs_budget_snip_micro_then_auto_compact(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="auto summary")])
    config = CompactionConfig(
        large_tool_result_chars=20,
        snip_keep_first=2,
        snip_keep_recent=3,
        micro_keep_recent_tool_results=1,
        compact_trigger_chars=100,
    )
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider, config=config)
    messages = [
        {"role": "user", "content": "start"},
        user_tool_result("big-old", "x" * 80),
        {"role": "assistant", "content": [{"type": "text", "text": "middle"}]},
        user_tool_result("recent", "y" * 80),
        {"role": "assistant", "content": [{"type": "text", "text": "tail"}]},
        {"role": "user", "content": "tail user"},
    ]

    result = manager.preprocess(messages)

    assert result == [{"role": "user", "content": "[Compacted]\n\nauto summary"}]
    assert list((tmp_path / ".transcripts").glob("*.jsonl"))
    assert list((tmp_path / ".task_outputs" / "tool-results").glob("*.txt"))


def test_reactive_compact_writes_summary_and_keeps_safe_tail(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="reactive summary")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)
    messages = [{"role": "user", "content": f"message {index}"} for index in range(8)]

    result = manager.reactive_compact(messages)

    assert result[0] == {"role": "user", "content": "[Reactive compact]\n\nreactive summary"}
    assert result[-1] == {"role": "user", "content": "message 7"}
    assert len(result) == 6


def test_reactive_compact_limit_allows_only_configured_retries(tmp_path):
    summary_provider = FakeProvider([ModelResponse(final_text="summary")])
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider)

    assert manager.can_reactive_retry() is True
    manager.record_reactive_retry()
    assert manager.can_reactive_retry() is False


def test_is_prompt_too_long_matches_common_error_text(tmp_path):
    manager = CompactionManager(
        root=tmp_path,
        summary_provider=FakeProvider([ModelResponse(final_text="summary")]),
    )

    assert manager.is_prompt_too_long(RuntimeError("prompt_too_long")) is True
    assert manager.is_prompt_too_long(RuntimeError("too many tokens")) is True
    assert manager.is_prompt_too_long(RuntimeError("network down")) is False


class FailingSummaryProvider:
    def __init__(self):
        self.calls = 0

    def create_message(self, messages, tools):
        self.calls += 1
        raise RuntimeError("summary failed")


def test_preprocess_skips_auto_compact_after_consecutive_failures(tmp_path):
    summary_provider = FailingSummaryProvider()
    config = CompactionConfig(compact_trigger_chars=1, max_auto_failures=2)
    manager = CompactionManager(root=tmp_path, summary_provider=summary_provider, config=config)
    messages = [{"role": "user", "content": "large enough"}]

    assert manager.preprocess(messages) == messages
    assert manager.preprocess(messages) == messages
    assert manager.preprocess(messages) == messages
    assert summary_provider.calls == 2

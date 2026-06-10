from pathlib import Path

from my_agent.core.compaction import (
    CompactionConfig,
    estimate_size,
    micro_compact,
    snip_compact,
    tool_result_budget,
)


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

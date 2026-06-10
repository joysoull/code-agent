from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


COMPACT_TOOL_RESULT = "<compact requested>"
TOOL_RESULT_COMPACTED = "[tool result compacted]"


@dataclass(frozen=True)
class CompactionConfig:
    transcript_dir: Path = Path(".my-agent/transcripts")
    large_tool_result_chars: int = 100_000
    snip_keep_first: int = 4
    snip_keep_recent: int = 12
    micro_keep_recent_tool_results: int = 4
    compact_trigger_chars: int = 120_000
    reactive_trigger_chars: int = 80_000
    max_auto_failures: int = 2


def estimate_size(messages: list[dict[str, Any]]) -> int:
    return len(str(messages))


def _copy_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        copied_content = [
            dict(item) if isinstance(item, dict) else item
            for item in content
        ]
        return {**message, "content": copied_content}
    return dict(message)


def _tool_result_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [
        item
        for item in content
        if isinstance(item, dict) and item.get("type") == "tool_result"
    ]


def _tool_use_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [
        item
        for item in content
        if isinstance(item, dict) and item.get("type") == "tool_use"
    ]


def message_has_tool_use(message: dict[str, Any]) -> bool:
    return bool(_tool_use_blocks(message))


def is_tool_result_message(message: dict[str, Any]) -> bool:
    return bool(_tool_result_blocks(message))


def _is_matching_tool_result(message: dict[str, Any], tool_use_id: str) -> bool:
    return any(
        block.get("tool_use_id") == tool_use_id
        for block in _tool_result_blocks(message)
    )


def _safe_tool_result_filename(tool_use_id: str) -> str:
    safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", tool_use_id).strip("._")
    return f"{safe_id or 'tool_result'}.txt"


def _persist_large_output(tool_use_id: str, content: str, config: CompactionConfig) -> Path:
    output_dir = config.transcript_dir / "tool-results"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / _safe_tool_result_filename(tool_use_id)
    counter = 2
    while path.exists():
        path = output_dir / f"{path.stem}-{counter}{path.suffix}"
        counter += 1
    path.write_text(content, encoding="utf-8")
    return path


def tool_result_budget(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for message in messages:
        copied = _copy_message(message)
        for block in _tool_result_blocks(copied):
            content = block.get("content", "")
            if isinstance(content, str) and len(content) > config.large_tool_result_chars:
                tool_use_id = str(block.get("tool_use_id", "tool_result"))
                saved_path = _persist_large_output(tool_use_id, content, config)
                block["content"] = f"[large tool output saved to {saved_path}]"
        compacted.append(copied)
    return compacted


def snip_compact(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    if len(messages) <= config.snip_keep_first + config.snip_keep_recent:
        return [_copy_message(message) for message in messages]

    first = [_copy_message(message) for message in messages[:config.snip_keep_first]]
    recent_start = max(config.snip_keep_first, len(messages) - config.snip_keep_recent)
    recent = [_copy_message(message) for message in messages[recent_start:]]
    middle = messages[config.snip_keep_first:recent_start]

    preserved: list[dict[str, Any]] = []
    snipped_count = 0
    index = 0
    while index < len(middle):
        message = middle[index]
        tool_uses = _tool_use_blocks(message)
        if (
            tool_uses
            and index + 1 < len(middle)
            and _is_matching_tool_result(middle[index + 1], str(tool_uses[0].get("id")))
        ):
            preserved.append(_copy_message(message))
            preserved.append(_copy_message(middle[index + 1]))
            index += 2
            continue
        snipped_count += 1
        index += 1

    marker = []
    if snipped_count:
        marker.append({
            "role": "user",
            "content": f"[snip compacted {snipped_count} older messages]",
        })
    return first + marker + preserved + recent


def micro_compact(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    tool_result_indexes = [
        index
        for index, message in enumerate(messages)
        if is_tool_result_message(message)
    ]
    keep = set(tool_result_indexes[-config.micro_keep_recent_tool_results:])
    compacted: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        copied = _copy_message(message)
        if index not in keep:
            for block in _tool_result_blocks(copied):
                block["content"] = TOOL_RESULT_COMPACTED
        compacted.append(copied)
    return compacted

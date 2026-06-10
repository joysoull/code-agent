from __future__ import annotations

import re
import json
import time
from dataclasses import dataclass
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

from my_agent.providers.base import ChatProvider


COMPACT_TOOL_RESULT = "<compact requested>"
TOOL_RESULT_COMPACTED = "[Earlier tool result compacted. Re-run if needed.]"


@dataclass(frozen=True)
class CompactionConfig:
    transcript_dir: Path = Path(".transcripts")
    tool_results_dir: Path = Path(".task_outputs/tool-results")
    tool_result_budget_bytes: int = 200_000
    persist_threshold_chars: int = 30_000
    persisted_preview_chars: int = 2_000
    snip_max_messages: int = 50
    snip_keep_head: int = 3
    micro_keep_recent_tool_results: int = 3
    compact_trigger_chars: int = 50_000
    max_auto_failures: int = 3
    reactive_tail_messages: int = 5
    max_reactive_retries: int = 1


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
    output_dir = config.tool_results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / _safe_tool_result_filename(tool_use_id)
    if not path.exists():
        path.write_text(content, encoding="utf-8")
    return path


def _persisted_output_marker(path: Path, content: str, config: CompactionConfig) -> str:
    return (
        "<persisted-output>\n"
        f"Full output: {path}\n"
        "Preview:\n"
        f"{content[:config.persisted_preview_chars]}\n"
        "</persisted-output>"
    )


def tool_result_budget(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    compacted = [_copy_message(message) for message in messages]
    if not compacted:
        return compacted

    last_message = compacted[-1]
    if last_message.get("role") != "user":
        return compacted

    blocks = [
        block
        for block in _tool_result_blocks(last_message)
        if isinstance(block.get("content"), str)
    ]
    total = sum(len(str(block.get("content", ""))) for block in blocks)
    if total <= config.tool_result_budget_bytes:
        return compacted

    def current_total() -> int:
        return sum(len(str(block.get("content", ""))) for block in blocks)

    ranked = sorted(
        blocks,
        key=lambda block: len(str(block.get("content", ""))),
        reverse=True,
    )
    for block in ranked:
        if total <= config.tool_result_budget_bytes:
            break
        content = str(block.get("content", ""))
        if len(content) <= config.persist_threshold_chars:
            continue
        tool_use_id = str(block.get("tool_use_id", "tool_result"))
        saved_path = _persist_large_output(tool_use_id, content, config)
        block["content"] = _persisted_output_marker(saved_path, content, config)
        total = current_total()
    return compacted


def snip_compact(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    if len(messages) <= config.snip_max_messages:
        return [_copy_message(message) for message in messages]

    first_end = config.snip_keep_head
    recent_count = max(0, config.snip_max_messages - config.snip_keep_head)
    recent_start = max(first_end, len(messages) - recent_count)
    if (
        first_end > 0
        and first_end < len(messages)
        and message_has_tool_use(messages[first_end - 1])
    ):
        tool_use_id = str(_tool_use_blocks(messages[first_end - 1])[0].get("id"))
        if _is_matching_tool_result(messages[first_end], tool_use_id):
            first_end += 1
            recent_start = max(first_end, recent_start)
    if (
        0 < recent_start < len(messages)
        and is_tool_result_message(messages[recent_start])
        and message_has_tool_use(messages[recent_start - 1])
    ):
        tool_use_id = str(_tool_use_blocks(messages[recent_start - 1])[0].get("id"))
        if _is_matching_tool_result(messages[recent_start], tool_use_id):
            recent_start -= 1
    if first_end >= recent_start:
        return [_copy_message(message) for message in messages]

    snipped_count = recent_start - first_end
    if snipped_count <= 0:
        return [_copy_message(message) for message in messages]

    first = [_copy_message(message) for message in messages[:first_end]]
    recent = [_copy_message(message) for message in messages[recent_start:]]
    marker = [{
        "role": "user",
        "content": f"[snipped {snipped_count} messages]",
    }]
    return first + marker + recent


def micro_compact(
    messages: list[dict[str, Any]],
    config: CompactionConfig,
) -> list[dict[str, Any]]:
    tool_result_count = sum(len(_tool_result_blocks(message)) for message in messages)
    keep_after = max(0, tool_result_count - config.micro_keep_recent_tool_results)
    compacted: list[dict[str, Any]] = []
    seen_tool_results = 0
    for message in messages:
        copied = _copy_message(message)
        for block in _tool_result_blocks(copied):
            seen_tool_results += 1
            content = block.get("content", "")
            if seen_tool_results <= keep_after and len(str(content)) > 120:
                block["content"] = TOOL_RESULT_COMPACTED
        compacted.append(copied)
    return compacted


class CompactionManager:
    def __init__(
        self,
        root: Path,
        summary_provider: ChatProvider,
        config: Optional[CompactionConfig] = None,
    ):
        self.root = root
        self.summary_provider = summary_provider
        self.config = config or CompactionConfig()
        self.auto_failures = 0
        self.reactive_retries = 0

    @property
    def transcript_dir(self) -> Path:
        return self.root / ".transcripts"

    @property
    def tool_results_dir(self) -> Path:
        return self.root / ".task_outputs" / "tool-results"

    def preprocess(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        output_config = replace(self.config, tool_results_dir=self.tool_results_dir)
        processed = tool_result_budget(messages, output_config)
        processed = snip_compact(processed, self.config)
        processed = micro_compact(processed, self.config)
        if estimate_size(processed) <= self.config.compact_trigger_chars:
            return processed
        if self.auto_failures >= self.config.max_auto_failures:
            return processed
        try:
            compacted = self.compact_history(processed)
        except Exception:
            self.auto_failures += 1
            return processed
        self.auto_failures = 0
        return compacted

    def write_transcript(self, messages: list[dict[str, Any]]) -> Path:
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        path = self.transcript_dir / f"transcript_{int(time.time() * 1000)}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for message in messages:
                handle.write(json.dumps(message, ensure_ascii=False, default=str))
                handle.write("\n")
        return path

    def summarize_history(
        self,
        messages: list[dict[str, Any]],
        focus: str = "",
    ) -> str:
        conversation = json.dumps(messages, ensure_ascii=False, default=str)
        focus_text = f"\nFocus: {focus}\n" if focus else "\n"
        prompt = (
            "Summarize this coding-agent conversation so work can continue.\n"
            "Preserve: current goal, key findings and decisions, files read or changed, "
            "remaining work, and user constraints."
            f"{focus_text}\n"
            f"{conversation[:80_000]}"
        )
        response = self.summary_provider.create_message(
            [{"role": "user", "content": prompt}],
            tools=[],
        )
        return response.final_text.strip() or "(empty summary)"

    def compact_history(
        self,
        messages: list[dict[str, Any]],
        focus: str = "",
    ) -> list[dict[str, Any]]:
        self.write_transcript(messages)
        summary = self.summarize_history(messages, focus=focus)
        return [{"role": "user", "content": f"[Compacted]\n\n{summary}"}]

    def reactive_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.write_transcript(messages)
        summary = self.summarize_history(messages)
        tail_start = max(0, len(messages) - self.config.reactive_tail_messages)
        if (
            0 < tail_start < len(messages)
            and is_tool_result_message(messages[tail_start])
            and message_has_tool_use(messages[tail_start - 1])
        ):
            tail_start -= 1
        return [
            {"role": "user", "content": f"[Reactive compact]\n\n{summary}"},
            *[_copy_message(message) for message in messages[tail_start:]],
        ]

    def can_reactive_retry(self) -> bool:
        return self.reactive_retries < self.config.max_reactive_retries

    def record_reactive_retry(self) -> None:
        self.reactive_retries += 1

    def reset_reactive_retries(self) -> None:
        self.reactive_retries = 0

    def is_prompt_too_long(self, exc: BaseException) -> bool:
        text = str(exc).lower()
        return "prompt_too_long" in text or "too many tokens" in text

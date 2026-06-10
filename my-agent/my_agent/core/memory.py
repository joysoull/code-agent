from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from my_agent.providers.base import ChatProvider


VALID_MEMORY_TYPES = {"user", "feedback", "project", "reference"}


@dataclass(frozen=True)
class MemoryConfig:
    memory_dir: Path = Path(".memory")
    index_filename: str = "MEMORY.md"
    consolidate_threshold: int = 10
    max_selection_items: int = 5


@dataclass(frozen=True)
class MemoryFile:
    filename: str
    name: str
    description: str
    type: str
    body: str


def _safe_slug(name: str) -> str:
    lowered = name.lower().strip()
    slug = re.sub(r"[^a-z0-9_.-]+", "-", lowered)
    slug = slug.strip(".-_")
    return slug or "memory"


def _clean_header_value(value: str) -> str:
    return " ".join(value.replace("\n", " ").split())


def _normalize_memory_type(mem_type: str) -> str:
    normalized = str(mem_type or "").strip().lower()
    if normalized not in VALID_MEMORY_TYPES:
        return "user"
    return normalized


def _parse_memory_text(filename: str, text: str) -> Optional[MemoryFile]:
    if not text.startswith("---\n"):
        return None
    try:
        _, header, body = text.split("---\n", 2)
    except ValueError:
        return None
    fields: dict[str, str] = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        fields[key.strip()] = value.strip()
    name = fields.get("name", "").strip()
    description = fields.get("description", "").strip()
    mem_type = _normalize_memory_type(fields.get("type", "user"))
    if not name or not description:
        return None
    return MemoryFile(
        filename=filename,
        name=name,
        description=description,
        type=mem_type,
        body=body.strip(),
    )


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    return str(content)


def _recent_user_text(messages: list[dict[str, Any]], limit: int = 3) -> str:
    user_parts = [
        _message_text(message)
        for message in messages
        if message.get("role") == "user"
    ]
    return "\n\n".join(part for part in user_parts[-limit:] if part).strip()


def _extract_json_array(text: str) -> Any:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError("No JSON array found")
    return json.loads(text[start:end + 1])


def _format_recent_messages(messages: list[dict[str, Any]], limit: int = 10) -> str:
    recent = messages[-limit:]
    lines: list[str] = []
    for message in recent:
        role = str(message.get("role", "unknown"))
        lines.append(f"{role}: {_message_text(message)}")
    return "\n\n".join(lines)


def _memory_objects_from_text(text: str) -> list[dict[str, Any]]:
    parsed = _extract_json_array(text)
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


class MemoryManager:
    def __init__(
        self,
        root: Path,
        selection_provider: Optional[ChatProvider] = None,
        extraction_provider: Optional[ChatProvider] = None,
        config: Optional[MemoryConfig] = None,
    ):
        self.root = root
        self.selection_provider = selection_provider
        self.extraction_provider = extraction_provider
        self.config = config or MemoryConfig()

    @property
    def memory_dir(self) -> Path:
        return self.root / self.config.memory_dir

    @property
    def index_path(self) -> Path:
        return self.memory_dir / self.config.index_filename

    def write_memory_file(
        self,
        name: str,
        mem_type: str,
        description: str,
        body: str,
    ) -> Path:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        safe_type = _normalize_memory_type(mem_type)
        safe_name = _clean_header_value(name)
        safe_description = _clean_header_value(description)
        filename = f"{_safe_slug(safe_name)}.md"
        path = self.memory_dir / filename
        text = (
            "---\n"
            f"name: {safe_name}\n"
            f"description: {safe_description}\n"
            f"type: {safe_type}\n"
            "---\n"
            f"{body.strip()}\n"
        )
        path.write_text(text, encoding="utf-8")
        self.rebuild_index()
        return path

    def rebuild_index(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            f"- [{memory.name}]({memory.filename}) - {memory.description}"
            for memory in self.list_memory_files()
        ]
        content = "\n".join(lines)
        if content:
            content += "\n"
        self.index_path.write_text(content, encoding="utf-8")

    def read_memory_index(self) -> str:
        if not self.index_path.exists():
            return ""
        return self.index_path.read_text(encoding="utf-8").strip()

    def list_memory_files(self) -> list[MemoryFile]:
        if not self.memory_dir.exists():
            return []
        memories: list[MemoryFile] = []
        for path in sorted(self.memory_dir.glob("*.md")):
            if path.name == self.config.index_filename:
                continue
            parsed = _parse_memory_text(
                path.name,
                path.read_text(encoding="utf-8"),
            )
            if parsed is not None:
                memories.append(parsed)
        return memories

    def read_memory_file(self, filename: str) -> Optional[str]:
        path = self.memory_dir / Path(filename).name
        if not path.exists() or path.name == self.config.index_filename:
            return None
        return path.read_text(encoding="utf-8")

    def select_relevant_memories(
        self,
        messages: list[dict[str, Any]],
        max_items: Optional[int] = None,
    ) -> list[str]:
        memories = self.list_memory_files()
        recent_text = _recent_user_text(messages)
        if not memories or not recent_text:
            return []
        limit = max_items or self.config.max_selection_items
        if self.selection_provider is not None:
            try:
                catalog = "\n".join(
                    f"{index}. {memory.name}: {memory.description}"
                    for index, memory in enumerate(memories, start=1)
                )
                prompt = (
                    "Select relevant memories for the current user request.\n"
                    "Return a JSON array of 1-based indices. Return [] if none apply.\n\n"
                    f"Recent user messages:\n{recent_text}\n\n"
                    f"Available memories:\n{catalog}"
                )
                response = self.selection_provider.create_message(
                    [{"role": "user", "content": prompt}],
                    tools=[],
                )
                raw_indices = _extract_json_array(response.final_text)
                selected: list[str] = []
                for raw_index in raw_indices:
                    if not isinstance(raw_index, int):
                        continue
                    if 1 <= raw_index <= len(memories):
                        filename = memories[raw_index - 1].filename
                        if filename not in selected:
                            selected.append(filename)
                    if len(selected) >= limit:
                        break
                return selected
            except Exception:
                pass
        return self._keyword_select(memories, recent_text, limit)

    def _keyword_select(
        self,
        memories: list[MemoryFile],
        recent_text: str,
        limit: int,
    ) -> list[str]:
        query_words = set(re.findall(r"[a-z0-9]+", recent_text.lower()))
        scored: list[tuple[int, str]] = []
        for memory in memories:
            haystack = f"{memory.name} {memory.description}".lower()
            memory_words = set(re.findall(r"[a-z0-9]+", haystack))
            score = len(query_words & memory_words)
            if score > 0:
                scored.append((score, memory.filename))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [filename for _, filename in scored[:limit]]

    def load_memories(self, messages: list[dict[str, Any]]) -> str:
        selected = self.select_relevant_memories(messages)
        contents = [
            content
            for filename in selected
            for content in [self.read_memory_file(filename)]
            if content
        ]
        if not contents:
            return ""
        return (
            "<relevant_memories>\n"
            + "\n\n".join(contents)
            + "\n</relevant_memories>"
        )

    def system_memory_section(self) -> str:
        index = self.read_memory_index()
        if not index:
            return ""
        return (
            "Memories available:\n"
            f"{index}\n\n"
            "Relevant memories are injected below. Respect user preferences from memory.\n"
            "When the user says 'remember' or expresses a clear preference, extract it as a memory."
        )

    def extract_memories(self, messages: list[dict[str, Any]]) -> int:
        if self.extraction_provider is None or not messages:
            return 0
        try:
            prompt = (
                "Extract durable memories from this coding-agent conversation.\n"
                "Return a JSON array of objects with name, type, description, and body.\n"
                "Allowed type values: user, feedback, project, reference.\n"
                "Return [] when there is nothing durable to remember.\n\n"
                f"Existing memories:\n{self.read_memory_index() or '(none)'}\n\n"
                f"Recent conversation:\n{_format_recent_messages(messages)}"
            )
            response = self.extraction_provider.create_message(
                [{"role": "user", "content": prompt}],
                tools=[],
            )
            written = 0
            for item in _memory_objects_from_text(response.final_text):
                name = str(item.get("name", "")).strip()
                description = str(item.get("description", "")).strip()
                body = str(item.get("body", "")).strip()
                if not name or not description or not body:
                    continue
                self.write_memory_file(
                    name=name,
                    mem_type=str(item.get("type", "user")),
                    description=description,
                    body=body,
                )
                written += 1
            return written
        except Exception:
            return 0

    def consolidate_memories(self) -> Optional[int]:
        memories = self.list_memory_files()
        if len(memories) < self.config.consolidate_threshold:
            return None
        if self.extraction_provider is None:
            return None
        try:
            catalog = "\n\n".join(
                (
                    f"Name: {memory.name}\n"
                    f"Type: {memory.type}\n"
                    f"Description: {memory.description}\n"
                    f"Body:\n{memory.body}"
                )
                for memory in memories
            )
            prompt = (
                "Consolidate these memory files into a smaller non-duplicative set.\n"
                "Return a JSON array of objects with name, type, description, and body.\n\n"
                f"{catalog}"
            )
            response = self.extraction_provider.create_message(
                [{"role": "user", "content": prompt}],
                tools=[],
            )
            objects = _memory_objects_from_text(response.final_text)
            valid_objects = [
                item for item in objects
                if str(item.get("name", "")).strip()
                and str(item.get("description", "")).strip()
                and str(item.get("body", "")).strip()
            ]
            if not valid_objects:
                return 0
            for path in self.memory_dir.glob("*.md"):
                if path.name != self.config.index_filename:
                    path.unlink()
            written = 0
            for item in valid_objects:
                self.write_memory_file(
                    name=str(item.get("name", "")).strip(),
                    mem_type=str(item.get("type", "user")),
                    description=str(item.get("description", "")).strip(),
                    body=str(item.get("body", "")).strip(),
                )
                written += 1
            self.rebuild_index()
            return written
        except Exception:
            return 0

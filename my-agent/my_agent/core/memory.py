from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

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

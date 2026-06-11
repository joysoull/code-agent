from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from my_agent.core.memory import MemoryManager


@dataclass(frozen=True)
class PromptContext:
    workspace: str
    enabled_tools: tuple[str, ...] = field(default_factory=tuple)
    skills_catalog: str = ""
    memory_index: str = ""


@dataclass
class PromptCacheStats:
    assemblies: int = 0
    cache_hits: int = 0


class SystemPromptManager:
    def __init__(
        self,
        root: Path,
        tool_names: Callable[[], list[str]],
        skills_catalog: Callable[[], str] | str = "",
        memory: Optional[MemoryManager] = None,
        extra_sections: Optional[dict[str, str]] = None,
    ):
        self.root = root
        self.tool_names = tool_names
        self.skills_catalog = skills_catalog
        self.memory = memory
        self.extra_sections = dict(extra_sections or {})
        self.stats = PromptCacheStats()
        self._last_context_key: Optional[str] = None
        self._last_prompt: Optional[str] = None

    def update_context(self, messages=None) -> PromptContext:
        catalog = (
            self.skills_catalog()
            if callable(self.skills_catalog)
            else str(self.skills_catalog or "")
        )
        memory_index = self.memory.read_memory_index() if self.memory is not None else ""
        return PromptContext(
            workspace=str(self.root),
            enabled_tools=tuple(self.tool_names()),
            skills_catalog=catalog.strip(),
            memory_index=memory_index.strip(),
        )

    def assemble_system_prompt(self, context: PromptContext) -> str:
        sections = [
            f"You are a coding agent at {context.workspace}. Act, don't explain.",
            f"Working directory: {context.workspace}",
            "Available tools: " + (
                ", ".join(context.enabled_tools) if context.enabled_tools else "(none)"
            ),
        ]
        if "todo_write" in context.enabled_tools:
            sections.append(
                "Before starting any multi-step task, use todo_write to plan your steps. "
                "Update status as you go."
            )
        task_tools = {
            "create_task",
            "list_tasks",
            "get_task",
            "claim_task",
            "complete_task",
        }
        if task_tools.issubset(set(context.enabled_tools)):
            sections.append(
                "For cross-session or dependency-based project work, use the "
                "task system: create_task, list_tasks, get_task, claim_task, "
                "and complete_task. Use todo_write for the current task's "
                "execution checklist."
            )
        if context.skills_catalog:
            skills_text = f"Skills available:\n{context.skills_catalog}"
            if "load_skill" in context.enabled_tools:
                skills_text += (
                    "\nUse load_skill to get full details when a task calls for a listed skill."
                )
            sections.append(skills_text)
        if "task" in context.enabled_tools:
            sections.append("For complex sub-problems, use task to spawn a subagent.")
        sections.append("Use tools to solve tasks. Destructive operations require approval.")
        if context.memory_index:
            sections.append(
                "Relevant memories:\n"
                f"{context.memory_index}\n\n"
                "Relevant memories are injected below when available."
            )
        for key in sorted(self.extra_sections):
            value = self.extra_sections[key].strip()
            if value:
                sections.append(value)
        return "\n\n".join(sections)

    def get_system_prompt(self, context: PromptContext) -> str:
        key = json.dumps(asdict(context), sort_keys=True, ensure_ascii=False, default=str)
        if key == self._last_context_key and self._last_prompt is not None:
            self.stats.cache_hits += 1
            return self._last_prompt
        prompt = self.assemble_system_prompt(context)
        self._last_context_key = key
        self._last_prompt = prompt
        self.stats.assemblies += 1
        return prompt

    def invalidate_cache(self) -> None:
        self._last_context_key = None
        self._last_prompt = None

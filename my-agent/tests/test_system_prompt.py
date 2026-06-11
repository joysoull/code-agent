from my_agent.core.system_prompt import PromptContext, SystemPromptManager


class MemoryStub:
    def __init__(self, index: str = ""):
        self.index = index

    def read_memory_index(self) -> str:
        return self.index


def test_update_context_uses_real_state_not_message_keywords(tmp_path):
    memory = MemoryStub("")
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash", "read_file"],
        skills_catalog="",
        memory=memory,
    )

    context = manager.update_context([
        {"role": "user", "content": "please remember this"}
    ])

    assert context.workspace == str(tmp_path)
    assert context.enabled_tools == ("bash", "read_file")
    assert context.skills_catalog == ""
    assert context.memory_index == ""


def test_assemble_system_prompt_includes_core_sections(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash", "read_file", "todo_write"],
        skills_catalog="",
        memory=None,
    )
    context = PromptContext(
        workspace=str(tmp_path),
        enabled_tools=("bash", "read_file", "todo_write"),
    )

    prompt = manager.assemble_system_prompt(context)

    assert f"You are a coding agent at {tmp_path}." in prompt
    assert f"Working directory: {tmp_path}" in prompt
    assert "Available tools: bash, read_file, todo_write" in prompt
    assert "Before starting any multi-step task, use todo_write" in prompt
    assert "Destructive operations require approval." in prompt


def test_assemble_system_prompt_loads_conditional_sections(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["task", "load_skill"],
        skills_catalog="- **code-review**: Review code.",
        memory=MemoryStub("- [Python](python.md) - Python style"),
    )
    context = manager.update_context([])

    prompt = manager.assemble_system_prompt(context)

    assert "Skills available:\n- **code-review**: Review code." in prompt
    assert "Use load_skill to get full details" in prompt
    assert "For complex sub-problems, use task to spawn a subagent." in prompt
    assert "Relevant memories:\n- [Python](python.md) - Python style" in prompt
    assert "Relevant memories are injected below when available." in prompt


def test_get_system_prompt_caches_equivalent_contexts(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="",
        memory=None,
    )
    context = PromptContext(workspace=str(tmp_path), enabled_tools=("bash",))

    first = manager.get_system_prompt(context)
    second = manager.get_system_prompt(context)

    assert second == first
    assert manager.stats.assemblies == 1
    assert manager.stats.cache_hits == 1


def test_get_system_prompt_reassembles_when_context_changes(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="",
        memory=None,
    )

    first = manager.get_system_prompt(
        PromptContext(workspace=str(tmp_path), enabled_tools=("bash",))
    )
    second = manager.get_system_prompt(
        PromptContext(workspace=str(tmp_path), enabled_tools=("bash", "glob"))
    )

    assert first != second
    assert manager.stats.assemblies == 2
    assert manager.stats.cache_hits == 0


def test_cache_key_handles_non_ascii_context_values(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: ["bash"],
        skills_catalog="- **审查**: 中文说明",
        memory=MemoryStub("- [偏好](pref.md) - 使用中文"),
    )
    context = manager.update_context([])

    prompt = manager.get_system_prompt(context)
    cached = manager.get_system_prompt(context)

    assert "中文说明" in prompt
    assert "使用中文" in prompt
    assert cached == prompt
    assert manager.stats.cache_hits == 1


def test_assemble_system_prompt_includes_task_system_guidance(tmp_path):
    manager = SystemPromptManager(
        root=tmp_path,
        tool_names=lambda: [
            "todo_write",
            "create_task",
            "list_tasks",
            "get_task",
            "claim_task",
            "complete_task",
        ],
        skills_catalog="",
        memory=None,
    )
    context = manager.update_context([])

    prompt = manager.assemble_system_prompt(context)

    assert "For cross-session or dependency-based project work" in prompt
    assert "create_task, list_tasks, get_task, claim_task, and complete_task" in prompt
    assert "Use todo_write for the current task's execution checklist." in prompt

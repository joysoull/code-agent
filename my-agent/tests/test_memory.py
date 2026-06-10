from my_agent.core.memory import MemoryConfig, MemoryManager
from my_agent.core.messages import ModelResponse


def test_write_memory_file_creates_frontmatter_and_index(tmp_path):
    manager = MemoryManager(root=tmp_path)

    path = manager.write_memory_file(
        name="Python style",
        mem_type="project",
        description="Project prefers pytest.",
        body="Use pytest tests for new behavior.",
    )

    assert path == tmp_path / ".memory" / "python-style.md"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert "name: Python style\n" in text
    assert "type: project\n" in text
    assert "description: Project prefers pytest.\n" in text
    assert text.endswith("Use pytest tests for new behavior.\n")

    index = (tmp_path / ".memory" / "MEMORY.md").read_text(encoding="utf-8")
    assert index == "- [Python style](python-style.md) - Project prefers pytest.\n"


def test_write_memory_file_sanitizes_filename(tmp_path):
    manager = MemoryManager(root=tmp_path)

    path = manager.write_memory_file(
        name="../Bad / path",
        mem_type="reference",
        description="Safe filename.",
        body="Body",
    )

    assert path.parent == tmp_path / ".memory"
    assert path.name == "bad-path.md"
    assert ".." not in path.name
    assert "/" not in path.name


def test_list_memory_files_reads_frontmatter_and_body(tmp_path):
    manager = MemoryManager(root=tmp_path)
    manager.write_memory_file(
        name="User shell",
        mem_type="user",
        description="User prefers PowerShell.",
        body="Use PowerShell examples.",
    )

    files = manager.list_memory_files()

    assert len(files) == 1
    assert files[0].filename == "user-shell.md"
    assert files[0].name == "User shell"
    assert files[0].type == "user"
    assert files[0].description == "User prefers PowerShell."
    assert files[0].body == "Use PowerShell examples."


def test_list_memory_files_excludes_index(tmp_path):
    memory_dir = tmp_path / ".memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text("- [Index](index.md)\n", encoding="utf-8")

    manager = MemoryManager(root=tmp_path)

    assert manager.list_memory_files() == []


class JsonSelectionProvider:
    def __init__(self, text: str):
        self.text = text
        self.messages_seen = []

    def create_message(self, messages, tools, system_context=""):
        self.messages_seen.append(messages)
        return ModelResponse(final_text=self.text)


class FailingSelectionProvider:
    def create_message(self, messages, tools, system_context=""):
        raise RuntimeError("selection failed")


def test_select_relevant_memories_uses_provider_json_indices(tmp_path):
    provider = JsonSelectionProvider("[2, 1, 99]")
    manager = MemoryManager(root=tmp_path, selection_provider=provider)
    manager.write_memory_file("Python", "project", "Python style", "Use pytest.")
    manager.write_memory_file("Shell", "user", "Shell preference", "Use PowerShell.")
    messages = [{"role": "user", "content": "How should shell commands be written?"}]

    selected = manager.select_relevant_memories(messages, max_items=2)

    assert selected == ["shell.md", "python.md"]
    assert "Return a JSON array" in provider.messages_seen[0][0]["content"]


def test_select_relevant_memories_falls_back_to_keywords(tmp_path):
    manager = MemoryManager(
        root=tmp_path,
        selection_provider=FailingSelectionProvider(),
    )
    manager.write_memory_file("Testing", "project", "Use pytest style", "Prefer pytest.")
    manager.write_memory_file("Shell", "user", "Use PowerShell", "Prefer PowerShell.")

    selected = manager.select_relevant_memories(
        [{"role": "user", "content": "Please add a pytest case."}],
        max_items=5,
    )

    assert selected == ["testing.md"]


def test_load_memories_wraps_selected_file_contents(tmp_path):
    provider = JsonSelectionProvider("[1]")
    manager = MemoryManager(root=tmp_path, selection_provider=provider)
    manager.write_memory_file("Python", "project", "Python style", "Use pytest.")

    text = manager.load_memories(
        [{"role": "user", "content": "Need Python test guidance."}]
    )

    assert text.startswith("<relevant_memories>\n")
    assert "name: Python" in text
    assert "Use pytest." in text
    assert text.endswith("</relevant_memories>")


def test_system_memory_section_includes_index_and_instruction(tmp_path):
    manager = MemoryManager(root=tmp_path)
    manager.write_memory_file("Python", "project", "Python style", "Use pytest.")

    section = manager.system_memory_section()

    assert section.startswith("Memories available:\n")
    assert "- [Python](python.md) - Python style" in section
    assert "Relevant memories are injected below." in section

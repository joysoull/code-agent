from my_agent.core.memory import MemoryConfig, MemoryManager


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

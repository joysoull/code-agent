from my_agent.tools.files import EditFileTool, GlobTool, ReadFileTool, WriteFileTool


def test_read_file_returns_file_contents_with_limit(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    tool = ReadFileTool(root=tmp_path)

    result = tool.run({"path": "notes.txt", "limit": 2})

    assert result.is_error is False
    assert result.content == "one\ntwo\n... (1 more lines)"


def test_write_file_creates_parent_directories(tmp_path):
    tool = WriteFileTool(root=tmp_path)

    result = tool.run({"path": "nested/out.txt", "content": "hello"})

    assert result.is_error is False
    assert (tmp_path / "nested" / "out.txt").read_text(encoding="utf-8") == "hello"
    assert "Wrote 5 bytes" in result.content


def test_edit_file_replaces_first_exact_match(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("print('old')\nprint('old')\n", encoding="utf-8")
    tool = EditFileTool(root=tmp_path)

    result = tool.run({
        "path": "app.py",
        "old_text": "print('old')",
        "new_text": "print('new')",
    })

    assert result.is_error is False
    assert path.read_text(encoding="utf-8") == "print('new')\nprint('old')\n"


def test_edit_file_reports_missing_text(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("print('hello')\n", encoding="utf-8")
    tool = EditFileTool(root=tmp_path)

    result = tool.run({
        "path": "app.py",
        "old_text": "missing",
        "new_text": "new",
    })

    assert result.is_error is True
    assert "text not found" in result.content.lower()


def test_glob_returns_matches_inside_workspace(tmp_path):
    (tmp_path / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "b.txt").write_text("", encoding="utf-8")
    tool = GlobTool(root=tmp_path)

    result = tool.run({"pattern": "*.py"})

    assert result.is_error is False
    assert result.content == "a.py"


def test_file_tools_reject_paths_outside_workspace(tmp_path):
    tool = ReadFileTool(root=tmp_path)

    result = tool.run({"path": "../outside.txt"})

    assert result.is_error is True
    assert "escapes workspace" in result.content.lower()

from my_agent import cli


class DummyProvider:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_build_loop_registers_load_skill_and_injects_catalog(tmp_path, monkeypatch):
    skills_dir = tmp_path / "skills" / "code-review"
    skills_dir.mkdir(parents=True)
    (skills_dir / "SKILL.md").write_text(
        "---\nname: code-review\ndescription: Review code for bugs.\n---\nBody\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    tool_names = [tool["name"] for tool in loop.registry.definitions()]
    assert tool_names == [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "todo_write",
        "task",
        "load_skill",
        "compact",
    ]
    assert loop.compaction is not None
    assert loop.compaction.summary_provider.kwargs["system"] == (
        "Summarize compacted coding-agent context. Respond with text only."
    )
    assert "Skills available:" in loop.provider.kwargs["system"]
    assert "- **code-review**: Review code for bugs." in loop.provider.kwargs["system"]


def test_build_loop_keeps_load_skill_out_of_subagent_tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    task_tool = loop.registry._tools["task"]
    child_tool_names = [tool.name for tool in task_tool.tools]
    assert child_tool_names == [
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
    ]

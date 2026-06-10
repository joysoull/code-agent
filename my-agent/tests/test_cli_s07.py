from my_agent import cli
from my_agent.core.messages import ModelResponse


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
    assert loop.provider.kwargs["system"] == "You are a coding agent."
    assert loop.system_prompt is not None
    prompt_context = loop.system_prompt.update_context([])
    system_prompt = loop.system_prompt.get_system_prompt(prompt_context)
    assert "Skills available:" in system_prompt
    assert "- **code-review**: Review code for bugs." in system_prompt
    assert (
        "Before starting any multi-step task, use todo_write to plan your steps."
        in system_prompt
    )
    assert (
        "For multi-step tasks, your first tool call must be todo_write."
        not in system_prompt
    )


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


def test_main_reuses_history_between_prompts(monkeypatch, capsys):
    class RecordingLoop:
        def __init__(self):
            self.calls = []

        def run(self, user_text, messages=None):
            self.calls.append((user_text, messages))
            return ModelResponse(final_text=f"reply:{user_text}")

    loop = RecordingLoop()
    inputs = iter(["first", "second", "q"])
    monkeypatch.setattr(cli, "build_loop", lambda: loop)
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))

    cli.main()

    assert loop.calls[0][0] == "first"
    assert loop.calls[1][0] == "second"
    assert isinstance(loop.calls[0][1], list)
    assert loop.calls[0][1] is loop.calls[1][1]
    assert "reply:first" in capsys.readouterr().out


def test_build_loop_configures_memory_manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    assert loop.memory is not None
    assert loop.memory.root == tmp_path
    assert loop.memory.selection_provider.kwargs["system"] == (
        "Select, extract, and consolidate durable coding-agent memories. "
        "Respond with JSON only when asked for JSON."
    )
    assert loop.memory.extraction_provider is loop.memory.selection_provider


def test_build_loop_configures_system_prompt_manager_with_all_tools(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    context = loop.system_prompt.update_context([])
    assert context.enabled_tools == (
        "bash",
        "read_file",
        "write_file",
        "edit_file",
        "glob",
        "todo_write",
        "task",
        "load_skill",
        "compact",
    )


def test_build_loop_configures_s11_recovery_fallback_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MODEL_ID", "test-model")
    monkeypatch.setenv("FALLBACK_MODEL_ID", "fallback-model")
    monkeypatch.setattr(cli, "AnthropicProvider", DummyProvider)
    monkeypatch.setattr(cli, "TerminalApprover", lambda: object())

    loop = cli.build_loop()

    assert loop.recovery.fallback_model == "fallback-model"


def test_main_prints_s11_title(monkeypatch, capsys):
    class RecordingLoop:
        def run(self, user_text, messages=None):
            return ModelResponse(final_text=f"reply:{user_text}")

    inputs = iter(["q"])
    prompts = []
    monkeypatch.setattr(cli, "build_loop", lambda: RecordingLoop())
    monkeypatch.setattr(
        "builtins.input", lambda prompt: prompts.append(prompt) or next(inputs)
    )

    cli.main()

    output = capsys.readouterr().out
    assert "my-agent s11: Error Recovery" in output
    assert prompts == ["s11 >> "]

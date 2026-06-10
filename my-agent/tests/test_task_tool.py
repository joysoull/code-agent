from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.messages import ModelResponse, ToolCall
from my_agent.providers.fake import FakeProvider
from my_agent.tools.base import ToolResult
from my_agent.tools.task import TaskTool


class RecordingTool:
    name = "bash"
    description = "Record command."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self):
        self.calls = []

    def run(self, input_data: dict) -> ToolResult:
        self.calls.append(input_data)
        return ToolResult(content="executed")


def test_task_tool_runs_subagent_with_fresh_messages():
    provider = FakeProvider([ModelResponse(final_text="summary")])
    tool = TaskTool(
        provider_factory=lambda: provider,
        tools=[],
        hooks=HookRegistry(),
    )

    result = tool.run({"description": "inspect project"})

    assert result == ToolResult(content="summary")
    assert provider.messages_seen == [
        {"role": "user", "content": "inspect project"}
    ]


def test_task_tool_child_tools_still_trigger_hooks():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_sub_1",
                name="bash",
                input={"command": "echo hi"},
            )
        ]),
        ModelResponse(final_text="done"),
    ])
    tool = RecordingTool()
    observed = []
    hooks = HookRegistry()
    hooks.register(
        HookEvent.PRE_TOOL_USE,
        lambda tool_call: observed.append(tool_call.name),
    )
    task = TaskTool(
        provider_factory=lambda: provider,
        tools=[tool],
        hooks=hooks,
    )

    result = task.run({"description": "run command"})

    assert result == ToolResult(content="done")
    assert tool.calls == [{"command": "echo hi"}]
    assert observed == ["bash"]


def test_task_tool_rejects_missing_description():
    provider = FakeProvider([ModelResponse(final_text="unused")])
    tool = TaskTool(
        provider_factory=lambda: provider,
        tools=[],
        hooks=HookRegistry(),
    )

    result = tool.run({})

    assert result.is_error is True
    assert "description" in result.content.lower()

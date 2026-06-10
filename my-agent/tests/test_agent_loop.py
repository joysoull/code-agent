from my_agent.core.loop import AgentLoop
from my_agent.core.permissions import AutoApprover, PermissionManager, PermissionPolicy
from my_agent.providers.fake import FakeProvider
from my_agent.tools.base import ToolResult


class EchoTool:
    name = "echo"
    description = "Return the given text."
    input_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=f"echo:{input_data['text']}")


class StaticTool:
    def __init__(self, name: str, content: str):
        self.name = name
        self.content = content
        self.description = f"Return {content}."
        self.input_schema = {"type": "object", "properties": {}}

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=self.content)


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


def test_agent_loop_executes_tool_and_returns_final_text():
    provider = FakeProvider.tool_then_text(
        tool_name="echo",
        tool_input={"text": "hello"},
        final_text="done",
    )
    loop = AgentLoop(provider=provider, tools=[EchoTool()])

    result = loop.run("say hello")

    assert result.final_text == "done"
    assert provider.messages_seen[-1]["role"] == "user"
    assert provider.messages_seen[-1]["content"][0]["type"] == "tool_result"
    assert provider.messages_seen[-1]["content"][0]["content"] == "echo:hello"


def test_agent_loop_executes_multiple_tool_calls_in_order():
    provider = FakeProvider.tools_then_text(
        tool_calls=[
            ("first_tool", {}, "toolu_fake_1"),
            ("second_tool", {}, "toolu_fake_2"),
        ],
        final_text="done",
    )
    loop = AgentLoop(
        provider=provider,
        tools=[
            StaticTool(name="first_tool", content="first"),
            StaticTool(name="second_tool", content="second"),
        ],
    )

    result = loop.run("run both")

    assert result.final_text == "done"
    assert provider.messages_seen[-1]["content"][0]["content"] == "first"
    assert provider.messages_seen[-1]["content"][1]["content"] == "second"


def test_agent_loop_returns_permission_denied_without_executing_tool(tmp_path):
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "sudo reboot"},
        final_text="done",
    )
    tool = RecordingTool()
    permission = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    loop = AgentLoop(provider=provider, tools=[tool], permission=permission)

    loop.run("reboot")

    assert tool.calls == []
    result = provider.messages_seen[-1]["content"][0]
    assert result["is_error"] is True
    assert "permission denied" in result["content"].lower()


def test_agent_loop_executes_tool_when_permission_allows(tmp_path):
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "rm temp.txt"},
        final_text="done",
    )
    tool = RecordingTool()
    permission = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    loop = AgentLoop(provider=provider, tools=[tool], permission=permission)

    loop.run("remove temp")

    assert tool.calls == [{"command": "rm temp.txt"}]

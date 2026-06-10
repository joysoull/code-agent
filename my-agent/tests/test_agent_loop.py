from my_agent.core.loop import AgentLoop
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

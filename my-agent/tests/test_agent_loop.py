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

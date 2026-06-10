from types import SimpleNamespace

from my_agent.providers.anthropic import AnthropicProvider


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="I will inspect the workspace."),
                SimpleNamespace(
                    type="tool_use",
                    id="toolu_1",
                    name="bash",
                    input={"command": "pwd"},
                ),
            ]
        )


class FakeClient:
    def __init__(self):
        self.messages = FakeMessages()


def test_anthropic_provider_converts_text_and_tool_use_blocks():
    client = FakeClient()
    provider = AnthropicProvider(
        model="claude-test",
        client=client,
        system="test system",
    )

    response = provider.create_message(
        messages=[{"role": "user", "content": "where am I?"}],
        tools=[{
            "name": "bash",
            "description": "Run a shell command.",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        }],
    )

    assert client.messages.calls[0]["model"] == "claude-test"
    assert client.messages.calls[0]["system"] == "test system"
    assert response.final_text == "I will inspect the workspace."
    assert response.tool_calls[0].id == "toolu_1"
    assert response.tool_calls[0].name == "bash"
    assert response.tool_calls[0].input == {"command": "pwd"}

from types import SimpleNamespace
import sys

from my_agent.providers.anthropic import AnthropicProvider


class FakeMessages:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="tool_use",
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
    assert client.messages.calls[0]["max_tokens"] == 8000
    assert response.final_text == "I will inspect the workspace."
    assert response.stop_reason == "tool_use"
    assert response.tool_calls[0].id == "toolu_1"
    assert response.tool_calls[0].name == "bash"
    assert response.tool_calls[0].input == {"command": "pwd"}


def test_anthropic_provider_disables_environment_proxy(monkeypatch):
    captured_kwargs = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace(Anthropic=FakeAnthropic),
    )

    AnthropicProvider(
        model="claude-test",
        api_key="test-key",
        base_url="https://api.deepseek.com/anthropic",
    )

    assert "http_client" in captured_kwargs
    assert captured_kwargs["http_client"]._trust_env is False


def test_anthropic_provider_appends_request_scoped_system_context():
    client = FakeClient()
    provider = AnthropicProvider(
        model="claude-test",
        client=client,
        system="base system",
    )

    provider.create_message(
        messages=[{"role": "user", "content": "hello"}],
        tools=[],
        system_context="Memories available:\n- [Python](python.md) - Python style",
    )

    assert client.messages.calls[0]["system"] == (
        "base system\n\n"
        "Memories available:\n- [Python](python.md) - Python style"
    )
    assert provider.system == "base system"


def test_anthropic_provider_accepts_request_scoped_max_tokens_and_model():
    client = FakeClient()
    provider = AnthropicProvider(
        model="primary-model",
        client=client,
        system="test system",
    )

    provider.create_message(
        messages=[{"role": "user", "content": "continue"}],
        tools=[],
        max_tokens=64000,
        model="fallback-model",
    )

    assert client.messages.calls[0]["model"] == "fallback-model"
    assert client.messages.calls[0]["max_tokens"] == 64000
    assert provider.model == "primary-model"

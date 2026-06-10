from typing import Any

from my_agent.core.messages import ModelResponse, ToolCall


class FakeProvider:
    def __init__(self, responses: list[ModelResponse]):
        self._responses = list(responses)
        self.messages_seen: list[dict[str, Any]] = []

    @classmethod
    def tool_then_text(
        cls,
        tool_name: str,
        tool_input: dict[str, Any],
        final_text: str,
    ) -> "FakeProvider":
        return cls([
            ModelResponse(tool_calls=[
                ToolCall(id="toolu_fake_1", name=tool_name, input=tool_input)
            ]),
            ModelResponse(final_text=final_text),
        ])

    @classmethod
    def tools_then_text(
        cls,
        tool_calls: list[tuple[str, dict[str, Any], str]],
        final_text: str,
    ) -> "FakeProvider":
        return cls([
            ModelResponse(tool_calls=[
                ToolCall(id=tool_id, name=name, input=tool_input)
                for name, tool_input, tool_id in tool_calls
            ]),
            ModelResponse(final_text=final_text),
        ])

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        self.messages_seen = [dict(message) for message in messages]
        if not self._responses:
            raise AssertionError("FakeProvider has no responses left")
        return self._responses.pop(0)

from typing import Any, Protocol

from my_agent.core.messages import ModelResponse


class ChatProvider(Protocol):
    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        ...

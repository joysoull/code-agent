import os
from typing import Any, Optional

import httpx

from my_agent.core.messages import ModelResponse, ToolCall


class AnthropicProvider:
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        system: str = "You are a coding agent. Use tools to solve tasks.",
        client: Any = None,
    ):
        self.model = model
        self.system = system
        self.client = client or self._build_client(api_key, base_url)

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        # provider 边界负责格式适配：loop 只认识内部结构，不直接依赖 Anthropic SDK。
        response = self.client.messages.create(
            model=self.model,
            system=self.system,
            messages=messages,
            tools=tools,
            max_tokens=8000,
        )

        content: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []
        for block in response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
                text_parts.append(block.text)
            elif block.type == "tool_use":
                content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
                tool_calls.append(ToolCall(
                    id=block.id,
                    name=block.name,
                    input=dict(block.input),
                ))

        return ModelResponse(
            content=content,
            tool_calls=tool_calls,
            final_text="\n".join(part for part in text_parts if part).strip(),
        )

    def _build_client(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
    ) -> Any:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError(
                "AnthropicProvider requires the 'anthropic' package. "
                "Install project dependencies before using the real provider."
            ) from exc

        kwargs: dict[str, Any] = {
            "api_key": api_key or os.getenv("ANTHROPIC_API_KEY"),
            # Windows 上 httpx 可能从系统环境继承代理配置，导致 DeepSeek TLS 握手 EOF。
            "http_client": httpx.Client(trust_env=False),
        }
        resolved_base_url = base_url or os.getenv("ANTHROPIC_BASE_URL")
        if resolved_base_url:
            kwargs["base_url"] = resolved_base_url
        return Anthropic(**kwargs)

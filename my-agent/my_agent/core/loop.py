from typing import Any

from my_agent.core.messages import ModelResponse
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool


class AgentLoop:
    def __init__(self, provider: ChatProvider, tools: list[Tool]):
        self.provider = provider
        self.tools = {tool.name: tool for tool in tools}

    def run(self, user_text: str) -> ModelResponse:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_text}
        ]
        tool_defs = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self.tools.values()
        ]

        while True:
            response = self.provider.create_message(messages, tool_defs)
            messages.append({"role": "assistant", "content": response.content})
            if not response.tool_calls:
                return response

            tool_results: list[dict[str, Any]] = []
            for tool_call in response.tool_calls:
                # s01 的核心分工：模型决定调用什么工具，harness 只负责执行并回传结果。
                tool = self.tools[tool_call.name]
                result = tool.run(tool_call.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": result.content,
                    "is_error": result.is_error,
                })

            # tool_result 作为 user 消息回灌，下一轮模型才能基于真实环境继续推理。
            messages.append({"role": "user", "content": tool_results})

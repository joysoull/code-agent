from typing import Any, Iterable

from my_agent.tools.base import Tool, ToolResult


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]):
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]

    def run(self, name: str, input_data: dict[str, Any]) -> ToolResult:
        # s02 的扩展点：loop 不关心具体工具实现，只按名称交给 registry 分发。
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                content=f"Error: unknown tool '{name}'",
                is_error=True,
            )
        return tool.run(input_data)

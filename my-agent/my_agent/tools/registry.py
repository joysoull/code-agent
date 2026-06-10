"""工具注册表：集中管理所有可用工具，负责 schema 暴露与运行时分发。

设计要点：
- 解耦 Agent Loop 与具体工具实现：loop 只需知道工具名称，由 registry 负责查找并转发。
- 初始化时校验名称唯一性，防止重复注册导致调用歧义。
- definitions() 输出可直接作为 LLM function-calling 的 tools 参数。
"""

from typing import Any, Iterable

from my_agent.tools.base import Tool, ToolResult


class ToolRegistry:
    """工具注册表，维护 name → Tool 实例的映射。

    生命周期：
    1. 构造阶段：传入工具实例列表，建立索引并校验名称唯一性。
    2. 运行阶段：Agent Loop 调用 definitions() 获取 schema，LLM 返回 tool_use 后调用 run() 分发执行。

    Attributes:
        _tools: 内部字典，键为工具名，值为工具实例。
    """

    def __init__(self, tools: Iterable[Tool]):
        """初始化注册表。

        Args:
            tools: 可迭代工具实例集合。若存在同名工具，立即抛出 ValueError，避免运行时歧义。
        """
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name}")
            self._tools[tool.name] = tool

    def definitions(self) -> list[dict[str, Any]]:
        """生成供 LLM 使用的工具定义列表。

        Returns:
            符合 function-calling 规范的 schema 列表，每条包含 name、description、input_schema。
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self._tools.values()
        ]

    def run(self, name: str, input_data: dict[str, Any]) -> ToolResult:
        """按名称分发工具调用。

        s02 的扩展点：Agent Loop 不关心具体工具实现，只按名称交给 registry 分发。
        若工具不存在，返回错误结果而非抛异常，保证 loop 的稳定性。

        Args:
            name: LLM 请求的 tool_use 名称。
            input_data: LLM 提供的参数字典。

        Returns:
            ToolResult: 工具正常输出，或 "unknown tool" 错误信息。
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                content=f"Error: unknown tool '{name}'",
                is_error=True,
            )
        return tool.run(input_data)

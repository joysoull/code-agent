"""工具抽象层：定义所有工具必须遵循的契约与统一返回结构。

本模块仅包含两个核心概念：
- ToolResult：不可变的工具执行结果，区分正常输出与错误输出。
- Tool（Protocol）：所有具体工具必须实现的接口，保证 Agent Loop 可以以统一方式调用任意工具。
"""

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolResult:
    """工具执行结果的统一封装。

    Attributes:
        content: 工具返回的文本内容，或错误描述。
        is_error: 若为 True，表示 content 为错误信息；Agent Loop 可据此决定是否重试或终止。
    """
    content: str
    is_error: bool = False


class Tool(Protocol):
    """工具协议：所有可注册工具必须实现的接口。

    任何满足此协议的具体类都可被 ToolRegistry 收录并暴露给 LLM。
    类属性用于生成 function-calling 所需的 schema，run() 负责实际执行。

    Attributes:
        name: 工具唯一标识名，与 LLM 的 tool_use 名称对应。
        description: 工具功能描述，直接影响 LLM 的调用决策。
        input_schema: JSON Schema 字典，描述工具接受的参数结构与类型约束。
    """
    name: str
    description: str
    input_schema: dict[str, Any]

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行工具逻辑。

        Args:
            input_data: LLM 传来的参数字典，键与 input_schema 中定义的 properties 对应。

        Returns:
            ToolResult: 封装后的输出内容或错误信息。
        """
        ...

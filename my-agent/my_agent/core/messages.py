from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    """模型请求调用单个工具的数据载体。

    字段语义：
    - id:   provider 生成的唯一标识，用于将 tool_result 与 tool_use 配对。
    - name: 要调用的工具名称，需与 ToolRegistry 中的注册名一致。
    - input: 模型生成的参数字典，由 harness 直接透传给工具执行器。

    设计说明：
    使用 frozen dataclass 保证不可变性，避免在循环传递中被意外修改。
    """
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ModelResponse:
    """单轮模型回复的统一结构。

    字段语义：
    - content:    原始内容块列表（通常为 Anthropic 风格的 content blocks），
                  保留原始结构便于后续序列化回消息历史。
    - tool_calls: 模型在本轮请求调用的工具列表；为空时表示模型已给出最终文本答案。
    - final_text: 从 content 中提取的纯文本摘要，用于直接展示或作为循环终止时的返回值。
    - stop_reason: provider 返回的停止原因；S11 用它识别 max_tokens 截断。

    边界说明：
    - 当 tool_calls 非空时，final_text 通常为空或仅含思考过程，不应视为最终用户可见答案。
    - default_factory 保证未传参时得到空列表而非可变默认值陷阱。
    """
    content: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
    stop_reason: str = ""

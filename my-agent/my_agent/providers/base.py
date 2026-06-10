from typing import Any, Optional, Protocol

from my_agent.core.messages import ModelResponse


class ChatProvider(Protocol):
    """大模型对话 Provider 的抽象协议。

    职责边界：
    - 封装与具体 LLM 服务（Anthropic、OpenAI、Fake 等）的通信细节。
    - 统一输入输出格式：loop 侧只认识内部结构（messages/tools），不直接依赖任何第三方 SDK。
    - 负责把模型返回的原始响应转换为项目内部定义的 ModelResponse，供 Agent 主循环消费。

    设计原则：
    - 新增真实模型支持时，只需实现该协议即可接入主循环，无需修改 loop 逻辑。
    - 流式/非流式、同步/异步的取舍由具体实现决定，协议层面保持最小化。
    """

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_context: str = "",
        max_tokens: int = 8000,
        model: Optional[str] = None,
    ) -> ModelResponse:
        """发起一次对话请求，返回模型响应。

        Args:
            messages: 符合 Anthropic 风格的消息列表，每条消息为 dict，包含 role 与 content。
                      具体 Provider 实现需在内部做必要的格式转换（如 OpenAI 的 system 消息外提）。
            tools: 工具描述列表，符合 OpenAI/Anthropic function calling 规范的字典结构。
            system_context: 本次请求追加到 system prompt 的临时上下文，不应持久修改 Provider 配置。
            max_tokens: 本次请求的输出 token 上限。
            model: 本次请求的模型覆盖；None 表示使用 provider 默认模型。

        Returns:
            ModelResponse: 标准化的模型响应，包含文本内容、工具调用请求及拼接后的最终文本。
        """
        ...

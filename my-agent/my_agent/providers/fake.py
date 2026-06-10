from typing import Any, Optional

from my_agent.core.messages import ModelResponse, ToolCall


class FakeProvider:
    """用于测试的伪 Provider，按预定序列返回模型响应。

    职责：
    - 在不调用真实 LLM 的情况下，模拟多轮对话中模型可能产生的工具调用与文本回复。
    - 记录每次 create_message 收到的 messages，便于测试侧断言 loop 是否正确构造了上下文。
    - 支持通过便捷工厂方法快速构造“先工具调用、后文本回复”等常见测试场景。

    使用注意：
    - 内部维护一个响应队列，每次 create_message 消费队首元素；队列耗尽后会抛出 AssertionError。
    - 不处理 tools 参数，因为 FakeProvider 的返回值完全由构造时预设的 responses 决定。
    """

    def __init__(self, responses: list[ModelResponse]):
        """初始化 FakeProvider。

        Args:
            responses: 预设的模型响应队列，按调用顺序依次返回。
        """
        self._responses = list(responses)
        self.messages_seen: list[dict[str, Any]] = []
        self.system_contexts_seen: list[str] = []
        self.max_tokens_seen: list[int] = []
        self.models_seen: list[Optional[str]] = []

    @classmethod
    def tool_then_text(
        cls,
        tool_name: str,
        tool_input: dict[str, Any],
        final_text: str,
    ) -> "FakeProvider":
        """工厂方法：构造“单次工具调用 + 最终文本回复”的两轮响应序列。

        典型场景：测试一个工具调用后模型总结结果并结束任务。

        Args:
            tool_name: 模拟调用的工具名称。
            tool_input: 模拟传入的工具参数。
            final_text: 第二轮返回的最终文本内容。

        Returns:
            FakeProvider: 配置好两阶段响应的伪 Provider 实例。
        """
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
        """工厂方法：构造“批量工具调用 + 最终文本回复”的两轮响应序列。

        典型场景：测试模型在一次回复中并行发起多个工具调用，随后统一总结。

        Args:
            tool_calls: 工具调用三元组列表，每项为 (tool_name, tool_input, tool_call_id)。
            final_text: 第二轮返回的最终文本内容。

        Returns:
            FakeProvider: 配置好多工具调用响应的伪 Provider 实例。
        """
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
        system_context: str = "",
        max_tokens: int = 8000,
        model: Optional[str] = None,
    ) -> ModelResponse:
        """模拟发起对话请求，返回队列中的下一个预设响应。

        副作用：
        - 将本次收到的 messages 深拷贝保存到 self.messages_seen，供测试断言使用。
        - 从内部响应队列弹出并返回队首元素。

        Args:
            messages: 当前对话上下文消息列表；仅被记录，不影响返回值。
            tools: 当前可用工具描述列表；FakeProvider 不解析该参数。
            system_context: 本次请求附加的 system 上下文；仅记录供测试断言。
            max_tokens: 本次请求的输出 token 上限；仅记录供测试断言。
            model: 本次请求的模型覆盖；仅记录供测试断言。

        Returns:
            ModelResponse: 预设响应队列中的下一个响应。

        Raises:
            AssertionError: 当预设响应队列为空时抛出，提示测试用例响应数量不足。
        """
        self.messages_seen = [dict(message) for message in messages]
        self.system_contexts_seen.append(system_context)
        self.max_tokens_seen.append(max_tokens)
        self.models_seen.append(model)
        if not self._responses:
            raise AssertionError("FakeProvider has no responses left")
        return self._responses.pop(0)

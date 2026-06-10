import os
from typing import Any, Optional

import httpx

from my_agent.core.messages import ModelResponse, ToolCall


class AnthropicProvider:
    """基于 Anthropic SDK 的真实大模型 Provider。

    职责：
    - 封装与 Anthropic API（或兼容接口）的通信，负责鉴权、网络客户端构建及请求发送。
    - 将 Anthropic 特有的响应结构（messages.create 返回的 Message 对象）转换为项目内部的
      ModelResponse，使上层 loop 无需感知 SDK 差异。
    - 处理 Windows 平台下 httpx 代理继承导致的 TLS 握手异常等环境兼容问题。

    配置来源优先级（从高到低）：
    1. 构造参数传入的 api_key / base_url
    2. 环境变量 ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        system: str = "You are a coding agent. Use tools to solve tasks.",
        client: Any = None,
    ):
        """初始化 AnthropicProvider。

        Args:
            model: 模型名称，例如 "claude-sonnet-4" 或 "claude-3-5-sonnet-20241022"。
            api_key: Anthropic API Key；若未提供，则从环境变量 ANTHROPIC_API_KEY 读取。
            base_url: 自定义 API 基础地址；适用于私有化部署或代理转发场景。
            system: 系统提示词，作为 messages.create 的 system 参数传入。
            client: 外部注入的 Anthropic 客户端实例；主要用于测试或需要自定义 http_client 的场景。
                    为 None 时，内部调用 _build_client() 自动构建。
        """
        self.model = model
        self.system = system
        self.client = client or self._build_client(api_key, base_url)

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        system_context: str = "",
        max_tokens: int = 8000,
        model: Optional[str] = None,
    ) -> ModelResponse:
        """向 Anthropic API 发送对话请求，并标准化返回结果。

        格式适配说明：
        - 输入的 messages 与 tools 已在上层 loop 中按 Anthropic 风格构造，因此可直接透传。
        - 输出遍历 response.content 中的 block，区分 text 与 tool_use 两种类型：
          * text 块提取文本，追加到 content 与 final_text；
          * tool_use 块提取工具调用信息，封装为 ToolCall 对象。

        Args:
            messages: 消息列表，角色与内容格式需符合 Anthropic Messages API 要求。
            tools: 工具描述列表，Anthropic 工具定义格式。
            system_context: 本次请求追加到 system prompt 的临时上下文。
            max_tokens: 本次请求的输出 token 上限。
            model: 本次请求的模型覆盖；None 表示使用 self.model。

        Returns:
            ModelResponse: 包含原始内容块、工具调用列表及拼接后的最终文本。
        """
        # provider 边界负责格式适配：loop 只认识内部结构，不直接依赖 Anthropic SDK。
        request_system = self.system
        if system_context:
            request_system = f"{self.system}\n\n{system_context}"
        response = self.client.messages.create(
            model=model or self.model,
            system=request_system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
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
            stop_reason=getattr(response, "stop_reason", "") or "",
        )

    def _build_client(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
    ) -> Any:
        """构建 Anthropic 客户端实例。

        环境兼容性处理：
        - Windows 上 httpx 默认会读取系统代理环境变量，某些代理配置可能导致与 DeepSeek 等
          服务 TLS 握手失败（EOF）。因此显式传入 trust_env=False 的 httpx.Client，禁用代理继承。

        Args:
            api_key: 显式传入的 API Key；为 None 时回退到环境变量。
            base_url: 显式传入的 API 基础地址；为 None 时回退到环境变量。

        Returns:
            Anthropic: 配置好的 SDK 客户端实例。

        Raises:
            RuntimeError: 当 anthropic 包未安装时抛出，提示用户先安装依赖。
        """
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

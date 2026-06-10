from typing import Any, Callable

from my_agent.core.hooks import HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool, ToolResult


class TaskTool:
    """子代理委派工具，用于将复杂子任务拆分为独立的 AgentLoop 执行。

    设计要点：
    - 子代理拥有全新的上下文（不继承父代理的历史消息），从而避免长对话污染子任务。
    - 父代理仅接收子代理的 final_text（最终摘要），不会看到中间工具调用细节。
    - 子代理的工具集由调用方（通常是 CLI 组装层）显式传入，通常不包含 task 自身，
      以防止无限递归委派；也不包含 todo_write，避免子任务被父级的多步骤规划规则阻塞。
    - 通过 provider_factory 延迟创建 ChatProvider，确保子代理获得独立的模型连接/配置。
    """

    name = "task"
    description = (
        "Launch a subagent with fresh context for a complex subtask, "
        "then return only its final summary."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "description": {
                "type": "string",
                "description": "The complete task for the subagent to handle.",
            }
        },
        "required": ["description"],
    }

    def __init__(
        self,
        provider_factory: Callable[[], ChatProvider],
        tools: list[Tool],
        hooks: HookRegistry,
        max_turns: int = 30,
    ):
        """初始化 TaskTool。

        Args:
            provider_factory: 无参工厂函数，用于为每个子代理创建新的 ChatProvider 实例。
            tools: 子代理可用的工具列表（通常不含 task/todo_write，防止递归与规划冲突）。
            hooks: HookRegistry 实例，子代理的 AgentLoop 会复用同一套 hook 体系。
            max_turns: 子代理的最大对话轮数，默认 30。
        """
        self.provider_factory = provider_factory
        self.tools = tools
        self.hooks = hooks
        self.max_turns = max_turns

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """启动子代理处理描述中的子任务，并返回其最终摘要。

        流程：
        1. 校验 input_data["description"] 是否为非空字符串。
        2. 通过 provider_factory() 新建 ChatProvider，构造新的 AgentLoop。
        3. 调用 child_loop.run() 执行子任务，限制 max_turns 轮。
        4. 将子代理的 final_text 包装为 ToolResult 返回给父代理。

        Args:
            input_data: 包含 "description" 字段的字典。

        Returns:
            ToolResult: 成功时 content 为子代理摘要；失败时 is_error=True。
        """
        description = input_data.get("description")
        if not isinstance(description, str) or not description.strip():
            return ToolResult(
                content="Error: task.description is required.",
                is_error=True,
            )

        print("[Subagent spawned]")
        # 子代理使用新的 AgentLoop，因此不会继承父代理消息；父级只拿到最终摘要。
        child_loop = AgentLoop(
            provider=self.provider_factory(),
            tools=self.tools,
            hooks=self.hooks,
        )
        response = child_loop.run(description.strip(), max_turns=self.max_turns)
        print("[Subagent done]")

        return ToolResult(
            content=response.final_text or "(subagent returned no final text)"
        )

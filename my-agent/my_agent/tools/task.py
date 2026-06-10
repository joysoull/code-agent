from typing import Any, Callable

from my_agent.core.hooks import HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool, ToolResult


class TaskTool:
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
        self.provider_factory = provider_factory
        self.tools = tools
        self.hooks = hooks
        self.max_turns = max_turns

    def run(self, input_data: dict[str, Any]) -> ToolResult:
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

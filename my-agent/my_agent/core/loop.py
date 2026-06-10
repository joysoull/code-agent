from typing import Any, Optional

from my_agent.core.compaction import COMPACT_TOOL_RESULT, CompactionManager
from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.messages import ModelResponse
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool, ToolResult
from my_agent.tools.registry import ToolRegistry


TODO_UPDATE_REMINDER = "<reminder>Update your todos.</reminder>"
TODO_REQUIRED_MESSAGE = (
    "Error: todo_write required before other tools on multi-step tasks. "
    "Call todo_write first with pending steps."
)
MULTI_STEP_MARKERS = (
    " then ",
    " and ",
    " after ",
    " before ",
    "然后",
    "再",
    "并",
    "接着",
    ";",
    "；",
)


def looks_like_multistep_task(user_text: str) -> bool:
    normalized = f" {user_text.lower()} "
    return any(marker in normalized for marker in MULTI_STEP_MARKERS)


class AgentLoop:
    def __init__(
        self,
        provider: ChatProvider,
        tools: list[Tool],
        hooks: Optional[HookRegistry] = None,
        compaction: Optional[CompactionManager] = None,
    ):
        self.provider = provider
        self.registry = ToolRegistry(tools)
        self.hooks = hooks or HookRegistry()
        self.compaction = compaction

    def run(self, user_text: str, max_turns: Optional[int] = None) -> ModelResponse:
        self.hooks.trigger(HookEvent.USER_PROMPT_SUBMIT, user_text)
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_text}
        ]
        tool_defs = self.registry.definitions()
        rounds_since_todo = 0
        model_turns = 0
        has_todo_tool = any(tool_def["name"] == "todo_write" for tool_def in tool_defs)
        todo_required = has_todo_tool and looks_like_multistep_task(user_text)
        todo_used = False

        while True:
            if max_turns is not None and model_turns >= max_turns:
                # 子代理可能遇到模型反复调用工具的情况，这里用轮次上限兜底。
                return ModelResponse(final_text="Error: max turns reached")

            if rounds_since_todo >= 3:
                # s05: 长任务里提醒模型更新计划，避免连续执行工具后偏离原始步骤。
                messages.append({
                    "role": "user",
                    "content": TODO_UPDATE_REMINDER,
                })
                rounds_since_todo = 0

            if self.compaction is not None:
                messages = self.compaction.preprocess(messages)

            try:
                response = self.provider.create_message(messages, tool_defs)
            except Exception as exc:
                if (
                    self.compaction is not None
                    and self.compaction.is_prompt_too_long(exc)
                    and self.compaction.can_reactive_retry()
                ):
                    self.compaction.record_reactive_retry()
                    messages = self.compaction.reactive_compact(messages)
                    continue
                raise
            if self.compaction is not None:
                self.compaction.reset_reactive_retries()
            model_turns += 1
            messages.append({"role": "assistant", "content": response.content})
            if not response.tool_calls:
                force = self.hooks.trigger(HookEvent.STOP, messages, response)
                if force:
                    messages.append({"role": "user", "content": str(force)})
                    continue
                return response

            if (
                todo_required
                and not todo_used
                and not any(tool_call.name == "todo_write" for tool_call in response.tool_calls)
            ):
                # s05: 对多步骤任务做一次硬约束，防止模型跳过计划直接动手。
                messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_call.id,
                            "content": TODO_REQUIRED_MESSAGE,
                            "is_error": True,
                        }
                        for tool_call in response.tool_calls
                    ],
                })
                continue

            tool_results: list[dict[str, Any]] = []
            for tool_call in response.tool_calls:
                blocked = self.hooks.trigger(HookEvent.PRE_TOOL_USE, tool_call)
                if blocked is not None:
                    # hook 拦截也以 tool_result 回传，循环不关心具体是哪种扩展逻辑阻止了执行。
                    blocked_result = (
                        blocked
                        if isinstance(blocked, ToolResult)
                        else ToolResult(content=str(blocked), is_error=True)
                    )
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tool_call.id,
                        "content": blocked_result.content,
                        "is_error": blocked_result.is_error,
                    })
                    continue

                # s01 的核心分工：模型决定调用什么工具，harness 只负责执行并回传结果。
                if tool_call.name == "compact" and self.compaction is not None:
                    current_assistant_message = messages[-1]
                    compacted_messages = self.compaction.compact_history(
                        messages[:-1],
                        focus=str(tool_call.input.get("focus", "")),
                    )
                    messages = compacted_messages + [current_assistant_message]
                    result = ToolResult(
                        content=(
                            compacted_messages[0]["content"]
                            if compacted_messages
                            else COMPACT_TOOL_RESULT
                        )
                    )
                else:
                    result = self.registry.run(tool_call.name, tool_call.input)
                self.hooks.trigger(HookEvent.POST_TOOL_USE, tool_call, result)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": result.content,
                    "is_error": result.is_error,
                })

            if any(tool_call.name == "todo_write" for tool_call in response.tool_calls):
                todo_used = True
                rounds_since_todo = 0
            else:
                rounds_since_todo += 1

            # tool_result 作为 user 消息回灌，下一轮模型才能基于真实环境继续推理。
            messages.append({"role": "user", "content": tool_results})

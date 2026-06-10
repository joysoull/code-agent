from typing import Any, Optional

from my_agent.core.compaction import CompactionManager
from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.memory import MemoryManager
from my_agent.core.messages import ModelResponse
from my_agent.core.recovery import (
    CONTINUATION_PROMPT,
    RecoveryConfig,
    RecoveryState,
    with_retry,
)
from my_agent.core.system_prompt import SystemPromptManager
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool, ToolResult
from my_agent.tools.registry import ToolRegistry


TODO_UPDATE_REMINDER = "<reminder>Update your todos.</reminder>"


def _copy_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, list):
        return {
            **message,
            "content": [
                dict(item) if isinstance(item, dict) else item
                for item in content
            ],
        }
    return dict(message)


def _inject_memories_for_request(
    messages: list[dict[str, Any]],
    memory_turn: int,
    original_user_text: str,
    loaded_memories: str,
) -> list[dict[str, Any]]:
    request_messages = [_copy_message(message) for message in messages]
    if not loaded_memories:
        return request_messages
    if memory_turn < 0 or memory_turn >= len(request_messages):
        return request_messages
    target = request_messages[memory_turn]
    if (
        target.get("role") != "user"
        or target.get("content") != original_user_text
    ):
        return request_messages
    target["content"] = f"{loaded_memories}\n\n{target['content']}"
    return request_messages


class AgentLoop:
    """Agent 主循环：驱动模型-工具交互的回合制执行器。

    职责：
    - 接收用户输入并维护完整消息历史（messages）。
    - 每轮调用 provider 获取模型回复，若包含 tool_calls 则依次执行并回传结果。
    - 通过 hooks 在关键节点插入扩展逻辑（权限拦截、日志、后处理等）。
    - 通过 compaction 在上下文膨胀前做递进式压缩，防止 prompt 过长。

    关键细节：
    - 工具结果以 role="user" 的消息回灌到 messages，因此下一轮模型能基于真实执行结果继续推理。
    - max_turns 是模型回复次数的上限，用于子代理等场景防止无限循环。
    - rounds_since_todo 每 3 轮插入一次提醒，促使模型更新任务计划；若本轮调用了 todo_write 则重置计数。
    - compact 工具被模型主动调用时，会立即中断本轮剩余工具执行（break），因为历史已被替换为单条摘要。
    - 若 provider 抛出 prompt_too_long 异常且 compaction 允许应急重试，则触发 reactive_compact 保留尾部消息后重试。
    """

    def __init__(
        self,
        provider: ChatProvider,
        tools: list[Tool],
        hooks: Optional[HookRegistry] = None,
        compaction: Optional[CompactionManager] = None,
        memory: Optional[MemoryManager] = None,
        system_prompt: Optional[SystemPromptManager] = None,
        recovery: Optional[RecoveryConfig] = None,
    ):
        """初始化主循环。

        参数：
            provider:  负责与 LLM 交互的聊天提供者。
            tools:     本循环可用的工具列表，会被注册到 ToolRegistry。
            hooks:     可选的钩子注册表，用于在事件点插入拦截/扩展逻辑。
            compaction: 可选的上下文压缩管理器，在每次请求前预处理消息历史。
            memory:    可选的持久记忆管理器，用于请求级注入和回合结束后的记忆抽取。
            system_prompt: 可选的系统提示词管理器，用于运行时按真实状态组装 prompt。
            recovery: 可选的错误恢复配置，用于 S11 provider retry 和 max_tokens 恢复。
        """
        self.provider = provider
        self.registry = ToolRegistry(tools)
        self.hooks = hooks or HookRegistry()
        self.compaction = compaction
        self.memory = memory
        self.system_prompt = system_prompt
        self.recovery = recovery or RecoveryConfig()
        self.rounds_since_todo = 0

    def run(
        self,
        user_text: str,
        max_turns: Optional[int] = None,
        messages: Optional[list[dict[str, Any]]] = None,
    ) -> ModelResponse:
        """启动一次完整的用户请求处理流程。

        流程：
        1. 触发 USER_PROMPT_SUBMIT 钩子。
        2. 将 user_text 追加到消息历史。
        3. 进入 while True 循环，每轮请求模型并处理 tool_calls，直到模型不再请求工具或达到 max_turns。

        参数：
            user_text: 用户本轮输入的文本。
            max_turns: 模型回复次数上限，None 表示无限制。
            messages:  可选的已有消息历史，用于多轮对话或子代理复用上下文。

        返回：
            最终模型回复（不含 tool_calls 的 ModelResponse）。

        边界与容错：
        - 若传入的 messages 为 None，则内部新建空列表；后续通过 messages[:] 原地修改，保证调用者也能看到更新。
        - prompt_too_long 异常会尝试 reactive_compact 后重试，重试次数受 compaction 配置限制。
        - 任何非 prompt_too_long 异常都会直接向上抛出，由调用方处理。
        """
        self.hooks.trigger(HookEvent.USER_PROMPT_SUBMIT, user_text)
        if messages is None:
            messages = []
        messages.append({"role": "user", "content": user_text})
        memory_turn = len(messages) - 1
        loaded_memories = ""
        fallback_system_context = ""
        if self.memory is not None:
            loaded_memories = self.memory.load_memories(messages)
            fallback_system_context = self.memory.system_memory_section()
        recovery_state = RecoveryState()
        max_tokens = self.recovery.default_max_tokens
        tool_defs = self.registry.definitions()
        model_turns = 0

        while True:
            if max_turns is not None and model_turns >= max_turns:
                # 子代理可能遇到模型反复调用工具的情况，这里用轮次上限兜底。
                return ModelResponse(final_text="Error: max turns reached")

            if self.rounds_since_todo >= 3:
                # s05: 长任务里提醒模型更新计划，避免连续执行工具后偏离原始步骤。
                messages.append({
                    "role": "user",
                    "content": TODO_UPDATE_REMINDER,
                })
                self.rounds_since_todo = 0

            pre_compress = [_copy_message(message) for message in messages]
            if self.compaction is not None:
                messages[:] = self.compaction.preprocess(messages)

            request_messages = _inject_memories_for_request(
                messages,
                memory_turn,
                user_text,
                loaded_memories,
            )
            system_context = fallback_system_context
            if self.system_prompt is not None:
                prompt_context = self.system_prompt.update_context(messages)
                system_context = self.system_prompt.get_system_prompt(prompt_context)
            try:
                response = with_retry(
                    lambda: self.provider.create_message(
                        request_messages,
                        tool_defs,
                        system_context=system_context,
                        max_tokens=max_tokens,
                        model=recovery_state.current_model,
                    ),
                    recovery_state,
                    self.recovery,
                )
            except Exception as exc:
                if (
                    self.compaction is not None
                    and self.compaction.is_prompt_too_long(exc)
                    and not recovery_state.has_attempted_reactive_compact
                    and self.compaction.can_reactive_retry()
                ):
                    self.compaction.record_reactive_retry()
                    recovery_state.has_attempted_reactive_compact = True
                    messages[:] = self.compaction.reactive_compact(messages)
                    continue
                raise
            if self.compaction is not None:
                self.compaction.reset_reactive_retries()
            if response.stop_reason == "max_tokens":
                if not recovery_state.has_escalated:
                    max_tokens = self.recovery.escalated_max_tokens
                    recovery_state.has_escalated = True
                    continue
                model_turns += 1
                messages.append({"role": "assistant", "content": response.content})
                if recovery_state.continuation_count < self.recovery.max_continuations:
                    messages.append({"role": "user", "content": CONTINUATION_PROMPT})
                    recovery_state.continuation_count += 1
                    continue
                return response
            model_turns += 1
            messages.append({"role": "assistant", "content": response.content})
            if not response.tool_calls:
                force = self.hooks.trigger(HookEvent.STOP, messages, response)
                if force:
                    messages.append({"role": "user", "content": str(force)})
                    continue
                if self.memory is not None:
                    self.memory.extract_memories(pre_compress)
                    self.memory.consolidate_memories()
                return response

            tool_results: list[dict[str, Any]] = []
            compact_called = False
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
                    messages[:] = self.compaction.compact_history(
                        messages,
                        focus=str(tool_call.input.get("focus", "")),
                    )
                    result = ToolResult(
                        content="[Compacted. Conversation history has been summarized.]"
                    )
                    compact_called = True
                else:
                    result = self.registry.run(tool_call.name, tool_call.input)
                self.hooks.trigger(HookEvent.POST_TOOL_USE, tool_call, result)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": result.content,
                    "is_error": result.is_error,
                })
                if compact_called:
                    break

            if any(tool_call.name == "todo_write" for tool_call in response.tool_calls):
                self.rounds_since_todo = 0
            else:
                self.rounds_since_todo += 1

            # tool_result 作为 user 消息回灌，下一轮模型才能基于真实环境继续推理。
            messages.append({"role": "user", "content": tool_results})

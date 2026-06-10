import os
from pathlib import Path

from dotenv import load_dotenv

from my_agent.core.compaction import CompactionManager
from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.core.permissions import (
    PermissionManager,
    PermissionPolicy,
    TerminalApprover,
    permission_hook,
)
from my_agent.core.skills import SkillRegistry
from my_agent.providers.anthropic import AnthropicProvider
from my_agent.tools.base import ToolResult
from my_agent.tools.bash import BashTool
from my_agent.tools.compact import CompactTool
from my_agent.tools.files import EditFileTool, GlobTool, ReadFileTool, WriteFileTool
from my_agent.tools.skills import LoadSkillTool
from my_agent.tools.task import TaskTool
from my_agent.tools.todo import TodoWriteTool


def build_default_hooks(root: Path, permission: PermissionManager) -> HookRegistry:
    hooks = HookRegistry()

    def user_prompt_hook(user_text: str) -> None:
        print(f"[hook] UserPromptSubmit: working in {root}")

    def log_tool_hook(tool_call) -> None:
        preview = str(tool_call.input)[:120]
        print(f"[hook] PreToolUse: {tool_call.name} {preview}")

    def large_output_hook(tool_call, result: ToolResult) -> None:
        if len(result.content) > 100000:
            print(f"[hook] PostToolUse: large output from {tool_call.name}")

    def stop_summary_hook(messages, response) -> None:
        tool_count = sum(
            1
            for message in messages
            for item in (
                message.get("content")
                if isinstance(message.get("content"), list)
                else []
            )
            if isinstance(item, dict) and item.get("type") == "tool_result"
        )
        print(f"[hook] Stop: session used {tool_count} tool calls")

    # 权限作为 PreToolUse hook 注册，loop 不再直接依赖权限模块。
    hooks.register(HookEvent.USER_PROMPT_SUBMIT, user_prompt_hook)
    hooks.register(HookEvent.PRE_TOOL_USE, permission_hook(permission))
    hooks.register(HookEvent.PRE_TOOL_USE, log_tool_hook)
    hooks.register(HookEvent.POST_TOOL_USE, large_output_hook)
    hooks.register(HookEvent.STOP, stop_summary_hook)
    return hooks


def build_loop() -> AgentLoop:
    load_dotenv(override=True)
    model = os.environ["MODEL_ID"]
    root = Path.cwd()
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    skill_registry = SkillRegistry.from_directory(root / "skills")
    provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system=(
            f"You are a coding agent at {root}. "
            f"Skills available:\n{skill_registry.catalog()}\n"
            "Use load_skill to get full details when a task calls for a listed skill. "
            "Use tools to solve tasks. Destructive operations require approval. "
            "Before starting any multi-step task, use todo_write to plan your steps. "
            "Update status as you go. "
            "For complex sub-problems, use task to spawn a subagent."
        ),
    )
    summary_provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system="Summarize compacted coding-agent context. Respond with text only.",
    )

    def build_subagent_provider() -> AnthropicProvider:
        return AnthropicProvider(
            model=model,
            base_url=base_url,
            system=(
                f"You are a coding agent at {root}. "
                "Complete the task you were given, then return a concise summary. "
                "Do not delegate further."
            ),
        )

    permission = PermissionManager(
        policy=PermissionPolicy(workspace_root=root),
        approver=TerminalApprover(),
    )
    hooks = build_default_hooks(root=root, permission=permission)
    compaction = CompactionManager(root=root, summary_provider=summary_provider)

    base_tools = [
        BashTool(cwd=root),
        ReadFileTool(root=root),
        WriteFileTool(root=root),
        EditFileTool(root=root),
        GlobTool(root=root),
    ]
    # 子代理只拿基础工具，不拿 task/todo_write：避免递归委派，也避免子任务被父级规划规则阻塞。
    subagent_tools = [
        BashTool(cwd=root),
        ReadFileTool(root=root),
        WriteFileTool(root=root),
        EditFileTool(root=root),
        GlobTool(root=root),
    ]

    return AgentLoop(
        provider=provider,
        tools=[
            *base_tools,
            TodoWriteTool(),
            TaskTool(
                provider_factory=build_subagent_provider,
                tools=subagent_tools,
                hooks=hooks,
            ),
            LoadSkillTool(skill_registry),
            CompactTool(),
        ],
        hooks=hooks,
        compaction=compaction,
    )


def main() -> None:
    loop = build_loop()
    history = []
    print("my-agent s08: Context Compact")
    print("输入任务，回车发送；输入 q 退出。\n")

    while True:
        try:
            user_text = input("s08 >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user_text.lower() in {"", "q", "quit", "exit"}:
            return

        result = loop.run(user_text, messages=history)
        if result.final_text:
            print(result.final_text)


if __name__ == "__main__":
    main()

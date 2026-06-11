import os
from pathlib import Path

from dotenv import load_dotenv

from my_agent.core.compaction import CompactionManager
from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.core.memory import MemoryManager
from my_agent.core.permissions import (
    PermissionManager,
    PermissionPolicy,
    TerminalApprover,
    permission_hook,
)
from my_agent.core.recovery import RecoveryConfig
from my_agent.core.skills import SkillRegistry
from my_agent.core.system_prompt import SystemPromptManager
from my_agent.core.tasks import TaskManager
from my_agent.providers.anthropic import AnthropicProvider
from my_agent.tools.base import ToolResult
from my_agent.tools.bash import BashTool
from my_agent.tools.compact import CompactTool
from my_agent.tools.files import EditFileTool, GlobTool, ReadFileTool, WriteFileTool
from my_agent.tools.skills import LoadSkillTool
from my_agent.tools.task import TaskTool
from my_agent.tools.tasks import (
    ClaimTaskTool,
    CompleteTaskTool,
    CreateTaskTool,
    GetTaskTool,
    ListTasksTool,
)
from my_agent.tools.todo import TodoWriteTool


def build_default_hooks(root: Path, permission: PermissionManager) -> HookRegistry:
    """组装默认的 HookRegistry，注册一组用于日志、权限与统计的生命周期钩子。

    设计要点：
    - 权限检查不再由 AgentLoop 直接调用，而是通过 PRE_TOOL_USE hook 注入，
      实现 loop 与权限模块的解耦。
    - 钩子按注册顺序在同事件上链式执行，因此权限钩子会先执行，随后才是日志钩子。
    - 各钩子职责：
      1. user_prompt_hook: 用户提交提示时打印当前工作目录。
      2. permission_hook: 在工具执行前根据 PermissionPolicy 判断是否需要终端确认。
      3. log_tool_hook: 打印即将调用的工具名称与输入预览（前 120 字符）。
      4. large_output_hook: 若工具返回内容超过 100k 字符，打印警告，便于发现超大输出。
      5. stop_summary_hook: 会话结束时统计并打印本次会话的 tool_result 总数。

    Args:
        root: 当前工作目录（workspace root），用于日志与权限策略。
        permission: 已初始化的 PermissionManager，包装了策略与终端审批器。

    Returns:
        HookRegistry: 已注册全部默认钩子的实例，可直接绑定到 AgentLoop。
    """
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
    """组装并返回完整的 AgentLoop，包含模型、工具集、钩子与压缩管理器。

    组装流程：
    1. 读取环境变量（MODEL_ID、ANTHROPIC_BASE_URL）与当前工作目录 root。
    2. 从 skills/ 目录加载 SkillRegistry，主 provider 只保留最小系统提示词。
    3. 创建 summary_provider（专用于上下文压缩摘要的独立 provider）。
    4. 创建 build_subagent_provider 工厂函数，为子代理生成独立的 provider，
       其系统提示词要求子代理完成任务后返回简洁摘要，且不再继续委派。
    5. 初始化 PermissionManager（终端审批）与 HookRegistry（默认钩子）。
    6. 初始化 CompactionManager，绑定 summary_provider 与配置。
    7. 构建基础工具集（bash、read、write、edit、glob）。
    8. 构建子代理专用工具集（与基础工具相同，但不含 task/todo_write），
       防止递归委派和规划冲突。
    9. 将基础工具 + todo_write + task + load_skill + compact 组装为完整工具列表，
       并交给 SystemPromptManager 在每次请求前生成运行时系统提示词。

    关键设计：
    - 主代理拥有完整工具集（含 task、todo_write、compact），子代理仅保留基础工具。
    - CompactionManager 在 AgentLoop 内部通过四层递进压缩（落盘、截断、微压缩、LLM 摘要）
      控制上下文长度。
    - 权限检查通过 hook 注入，AgentLoop 本身不感知权限细节。

    Returns:
        AgentLoop: 已配置好 provider、tools、hooks、compaction 的完整代理循环实例。
    """
    load_dotenv(override=True)
    model = os.environ["MODEL_ID"]
    root = Path.cwd()
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    skill_registry = SkillRegistry.from_directory(root / "skills")
    provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system="You are a coding agent.",
    )
    summary_provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system="Summarize compacted coding-agent context. Respond with text only.",
    )
    memory_provider = AnthropicProvider(
        model=model,
        base_url=base_url,
        system=(
            "Select, extract, and consolidate durable coding-agent memories. "
            "Respond with JSON only when asked for JSON."
        ),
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
    memory_manager = MemoryManager(
        root=root,
        selection_provider=memory_provider,
        extraction_provider=memory_provider,
    )
    task_manager = TaskManager(root=root)
    tools = [
        *base_tools,
        TodoWriteTool(),
        TaskTool(
            provider_factory=build_subagent_provider,
            tools=subagent_tools,
            hooks=hooks,
        ),
        LoadSkillTool(skill_registry),
        CompactTool(),
        CreateTaskTool(task_manager),
        ListTasksTool(task_manager),
        GetTaskTool(task_manager),
        ClaimTaskTool(task_manager),
        CompleteTaskTool(task_manager),
    ]

    def tool_names() -> list[str]:
        return [tool.name for tool in tools]

    system_prompt = SystemPromptManager(
        root=root,
        tool_names=tool_names,
        skills_catalog=skill_registry.catalog,
        memory=memory_manager,
    )
    recovery = RecoveryConfig(fallback_model=os.getenv("FALLBACK_MODEL_ID"))

    return AgentLoop(
        provider=provider,
        tools=tools,
        hooks=hooks,
        compaction=compaction,
        memory=memory_manager,
        system_prompt=system_prompt,
        recovery=recovery,
    )


def main() -> None:
    """CLI 入口：构建 AgentLoop 并启动交互式命令行会话。

    交互逻辑：
    - 每次启动时调用 build_loop() 完成全部组装。
    - 提示符为 "s12 >> "，用户输入任务后回车发送。
    - 输入 q / quit / exit 或空行则退出程序。
    - 捕获 EOFError（Ctrl+D）与 KeyboardInterrupt（Ctrl+C）实现优雅退出。
    - 调用 loop.run(user_text, messages=history) 执行单轮对话，并打印最终文本。

    注意：
    - history 列表在 main() 中维护，但目前每次 run 后并未追加到 history，
      实际历史管理由 AgentLoop 内部负责。
    """
    loop = build_loop()
    history = []
    print("my-agent s12: Task System")
    print("输入任务，回车发送；输入 q 退出。\n")

    while True:
        try:
            user_text = input("s12 >> ").strip()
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

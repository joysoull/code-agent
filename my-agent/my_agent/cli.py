import os
from pathlib import Path

from dotenv import load_dotenv

from my_agent.core.loop import AgentLoop
from my_agent.core.permissions import PermissionManager, PermissionPolicy, TerminalApprover
from my_agent.providers.anthropic import AnthropicProvider
from my_agent.tools.bash import BashTool
from my_agent.tools.files import EditFileTool, GlobTool, ReadFileTool, WriteFileTool


def build_loop() -> AgentLoop:
    load_dotenv(override=True)
    model = os.environ["MODEL_ID"]
    root = Path.cwd()
    provider = AnthropicProvider(
        model=model,
        base_url=os.getenv("ANTHROPIC_BASE_URL"),
        system=(
            f"You are a coding agent at {root}. "
            "Use tools to solve tasks. Destructive operations require approval."
        ),
    )
    permission = PermissionManager(
        policy=PermissionPolicy(workspace_root=root),
        approver=TerminalApprover(),
    )
    return AgentLoop(
        provider=provider,
        tools=[
            BashTool(cwd=root),
            ReadFileTool(root=root),
            WriteFileTool(root=root),
            EditFileTool(root=root),
            GlobTool(root=root),
        ],
        permission=permission,
    )


def main() -> None:
    loop = build_loop()
    print("my-agent s03: Permission")
    print("输入任务，回车发送；输入 q 退出。\n")

    while True:
        try:
            user_text = input("s03 >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if user_text.lower() in {"", "q", "quit", "exit"}:
            return

        result = loop.run(user_text)
        if result.final_text:
            print(result.final_text)


if __name__ == "__main__":
    main()

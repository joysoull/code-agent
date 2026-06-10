import os
from pathlib import Path

from dotenv import load_dotenv

from my_agent.core.loop import AgentLoop
from my_agent.providers.anthropic import AnthropicProvider
from my_agent.tools.bash import BashTool


def build_loop() -> AgentLoop:
    load_dotenv(override=True)
    model = os.environ["MODEL_ID"]
    provider = AnthropicProvider(
        model=model,
        base_url=os.getenv("ANTHROPIC_BASE_URL"),
        system=(
            f"You are a coding agent at {Path.cwd()}. "
            "Use bash to solve tasks. Act, don't explain."
        ),
    )
    return AgentLoop(provider=provider, tools=[BashTool(cwd=Path.cwd())])


def main() -> None:
    loop = build_loop()
    print("my-agent s01: Agent Loop")
    print("输入任务，回车发送；输入 q 退出。\n")

    while True:
        try:
            user_text = input("s01 >> ").strip()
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

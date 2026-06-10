# S01 Python Agent Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the first working slice of a Python Claude Code style agent harness: provider abstraction, core loop, bash tool, fake-provider tests, Anthropic provider, and CLI.

**Architecture:** Keep the agent loop independent from model vendors and tools. The loop consumes a `ChatProvider` and a list of `Tool` instances, executes tool calls, appends tool results, and stops when the provider returns final text.

**Tech Stack:** Python 3.11+, pytest, optional Anthropic Python SDK for real API calls.

---

## File Structure

- Create: `my-agent/pyproject.toml` — package metadata, pytest config, optional Anthropic dependency.
- Create: `my-agent/README.md` — s01 usage notes.
- Create: `my-agent/my_agent/core/messages.py` — internal message and response dataclasses.
- Create: `my-agent/my_agent/core/loop.py` — core agent loop.
- Create: `my-agent/my_agent/providers/base.py` — provider protocol.
- Create: `my-agent/my_agent/providers/fake.py` — deterministic provider for tests.
- Create: `my-agent/my_agent/providers/anthropic.py` — non-streaming Anthropic Messages provider.
- Create: `my-agent/my_agent/tools/base.py` — tool protocol.
- Create: `my-agent/my_agent/tools/bash.py` — s01 bash tool.
- Create: `my-agent/my_agent/cli.py` — minimal REPL.
- Create: `my-agent/tests/test_agent_loop.py` — loop behavior tests.
- Create: `my-agent/tests/test_bash_tool.py` — bash behavior tests.

## Task 1: Core Loop Red-Green

**Files:**
- Create: `my-agent/tests/test_agent_loop.py`
- Create: `my-agent/my_agent/core/messages.py`
- Create: `my-agent/my_agent/core/loop.py`
- Create: `my-agent/my_agent/providers/base.py`
- Create: `my-agent/my_agent/providers/fake.py`
- Create: `my-agent/my_agent/tools/base.py`

- [ ] **Step 1: Write the failing test**

```python
from my_agent.core.loop import AgentLoop
from my_agent.providers.fake import FakeProvider
from my_agent.tools.base import Tool, ToolResult


class EchoTool:
    name = "echo"
    description = "Return the given text."
    input_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=f"echo:{input_data['text']}")


def test_agent_loop_executes_tool_and_returns_final_text():
    provider = FakeProvider.tool_then_text(
        tool_name="echo",
        tool_input={"text": "hello"},
        final_text="done",
    )
    loop = AgentLoop(provider=provider, tools=[EchoTool()])

    result = loop.run("say hello")

    assert result.final_text == "done"
    assert provider.messages_seen[-1]["role"] == "user"
    assert provider.messages_seen[-1]["content"][0]["type"] == "tool_result"
    assert provider.messages_seen[-1]["content"][0]["content"] == "echo:hello"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_agent_loop.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent'`.

- [ ] **Step 3: Write minimal implementation**

Implement:

```python
# my_agent/core/messages.py
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class ModelResponse:
    content: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
```

```python
# my_agent/tools/base.py
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


class Tool(Protocol):
    name: str
    description: str
    input_schema: dict[str, Any]

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        ...
```

```python
# my_agent/providers/base.py
from typing import Any, Protocol
from my_agent.core.messages import ModelResponse


class ChatProvider(Protocol):
    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        ...
```

```python
# my_agent/providers/fake.py
from typing import Any
from my_agent.core.messages import ModelResponse, ToolCall


class FakeProvider:
    def __init__(self, responses: list[ModelResponse]):
        self._responses = list(responses)
        self.messages_seen: list[dict[str, Any]] = []

    @classmethod
    def tool_then_text(
        cls,
        tool_name: str,
        tool_input: dict[str, Any],
        final_text: str,
    ) -> "FakeProvider":
        return cls([
            ModelResponse(tool_calls=[
                ToolCall(id="toolu_fake_1", name=tool_name, input=tool_input)
            ]),
            ModelResponse(final_text=final_text),
        ])

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        self.messages_seen = [dict(message) for message in messages]
        if not self._responses:
            raise AssertionError("FakeProvider has no responses left")
        return self._responses.pop(0)
```

```python
# my_agent/core/loop.py
from typing import Any
from my_agent.core.messages import ModelResponse
from my_agent.providers.base import ChatProvider
from my_agent.tools.base import Tool


class AgentLoop:
    def __init__(self, provider: ChatProvider, tools: list[Tool]):
        self.provider = provider
        self.tools = {tool.name: tool for tool in tools}

    def run(self, user_text: str) -> ModelResponse:
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": user_text}
        ]
        tool_defs = [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.input_schema,
            }
            for tool in self.tools.values()
        ]

        while True:
            response = self.provider.create_message(messages, tool_defs)
            messages.append({"role": "assistant", "content": response.content})
            if not response.tool_calls:
                return response

            tool_results: list[dict[str, Any]] = []
            for tool_call in response.tool_calls:
                tool = self.tools[tool_call.name]
                result = tool.run(tool_call.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call.id,
                    "content": result.content,
                    "is_error": result.is_error,
                })
            messages.append({"role": "user", "content": tool_results})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_agent_loop.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add my-agent/tests/test_agent_loop.py my-agent/my_agent
git commit -m "feat: add s01 agent loop core"
```

## Task 2: Bash Tool Red-Green

**Files:**
- Create: `my-agent/tests/test_bash_tool.py`
- Create: `my-agent/my_agent/tools/bash.py`

- [ ] **Step 1: Write the failing tests**

```python
from my_agent.tools.bash import BashTool


def test_bash_tool_returns_command_output(tmp_path):
    tool = BashTool(cwd=tmp_path)

    result = tool.run({"command": "python -c \"print('hello')\""})

    assert result.is_error is False
    assert result.content.strip() == "hello"


def test_bash_tool_blocks_obviously_dangerous_commands(tmp_path):
    tool = BashTool(cwd=tmp_path)

    result = tool.run({"command": "rm -rf /"})

    assert result.is_error is True
    assert "blocked" in result.content.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_bash_tool.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'my_agent.tools.bash'`.

- [ ] **Step 3: Write minimal implementation**

```python
from pathlib import Path
import subprocess
from typing import Any
from my_agent.tools.base import ToolResult


class BashTool:
    name = "bash"
    description = "Run a shell command in the current workspace."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self, cwd: str | Path):
        self.cwd = Path(cwd)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        command = str(input_data.get("command", ""))
        dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
        if any(pattern in command for pattern in dangerous):
            return ToolResult(content="Error: command blocked by s01 safety guard", is_error=True)

        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=self.cwd,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(content="Error: command timed out after 120s", is_error=True)
        output = (completed.stdout + completed.stderr).strip()
        return ToolResult(content=output or "(no output)", is_error=completed.returncode != 0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_bash_tool.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add my-agent/tests/test_bash_tool.py my-agent/my_agent/tools/bash.py
git commit -m "feat: add s01 bash tool"
```

## Task 3: Package, Anthropic Provider, and CLI

**Files:**
- Create: `my-agent/pyproject.toml`
- Create: `my-agent/README.md`
- Create: `my-agent/my_agent/__init__.py`
- Create: `my-agent/my_agent/core/__init__.py`
- Create: `my-agent/my_agent/providers/__init__.py`
- Create: `my-agent/my_agent/providers/anthropic.py`
- Create: `my-agent/my_agent/tools/__init__.py`
- Create: `my-agent/my_agent/cli.py`

- [ ] **Step 1: Add package files**

Create package metadata with pytest path support and dependencies:

```toml
[project]
name = "my-agent"
version = "0.1.0"
description = "A Python Claude Code style agent harness built chapter by chapter."
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.52.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0.0"]

[project.scripts]
my-agent = "my_agent.cli:main"

[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
```

- [ ] **Step 2: Add Anthropic provider**

```python
import os
from typing import Any

from anthropic import Anthropic

from my_agent.core.messages import ModelResponse, ToolCall


class AnthropicProvider:
    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        system: str = "You are a coding agent. Use tools to solve tasks.",
    ):
        self.model = model
        self.system = system
        self.client = Anthropic(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            base_url=base_url or os.getenv("ANTHROPIC_BASE_URL"),
        )

    def create_message(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelResponse:
        # provider 边界负责格式适配：loop 只认识内部结构，不直接依赖 Anthropic SDK。
        response = self.client.messages.create(
            model=self.model,
            system=self.system,
            messages=messages,
            tools=tools,
            max_tokens=8000,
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
        )
```

- [ ] **Step 3: Add CLI**

```python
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
        system=f"You are a coding agent at {Path.cwd()}. Use bash to solve tasks. Act, don't explain.",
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
```

- [ ] **Step 4: Run all tests**

Run: `python -m pytest -v`

Expected: all tests PASS.

- [ ] **Step 5: Commit**

Run:

```bash
git add my-agent/pyproject.toml my-agent/README.md my-agent/my_agent
git commit -m "feat: add s01 cli and anthropic provider"
```

## Self-Review

- Spec coverage: The plan covers provider abstraction, fake provider, Anthropic provider, core loop, bash tool, CLI, tests, and Chinese comment placement during implementation.
- Placeholder scan: No TBD/TODO placeholders remain.
- Type consistency: `ToolCall`, `ModelResponse`, `ToolResult`, `ChatProvider`, and `AgentLoop` names are consistent across tasks.

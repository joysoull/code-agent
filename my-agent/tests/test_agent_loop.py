from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.core.messages import ModelResponse, ToolCall
from my_agent.providers.fake import FakeProvider
from my_agent.tools.base import ToolResult
from my_agent.tools.todo import TodoWriteTool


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


class StaticTool:
    def __init__(self, name: str, content: str):
        self.name = name
        self.content = content
        self.description = f"Return {content}."
        self.input_schema = {"type": "object", "properties": {}}

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=self.content)


class RecordingTool:
    name = "bash"
    description = "Record command."
    input_schema = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self):
        self.calls = []

    def run(self, input_data: dict) -> ToolResult:
        self.calls.append(input_data)
        return ToolResult(content="executed")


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


def test_agent_loop_executes_multiple_tool_calls_in_order():
    provider = FakeProvider.tools_then_text(
        tool_calls=[
            ("first_tool", {}, "toolu_fake_1"),
            ("second_tool", {}, "toolu_fake_2"),
        ],
        final_text="done",
    )
    loop = AgentLoop(
        provider=provider,
        tools=[
            StaticTool(name="first_tool", content="first"),
            StaticTool(name="second_tool", content="second"),
        ],
    )

    result = loop.run("run both")

    assert result.final_text == "done"
    assert provider.messages_seen[-1]["content"][0]["content"] == "first"
    assert provider.messages_seen[-1]["content"][1]["content"] == "second"


def test_agent_loop_pre_tool_hook_blocks_without_executing_tool():
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "sudo reboot"},
        final_text="done",
    )
    tool = RecordingTool()
    hooks = HookRegistry()
    hooks.register(
        HookEvent.PRE_TOOL_USE,
        lambda tool_call: ToolResult(content="Permission denied: blocked", is_error=True),
    )
    loop = AgentLoop(provider=provider, tools=[tool], hooks=hooks)

    loop.run("reboot")

    assert tool.calls == []
    result = provider.messages_seen[-1]["content"][0]
    assert result["is_error"] is True
    assert "permission denied" in result["content"].lower()


def test_agent_loop_executes_tool_when_pre_tool_hooks_allow():
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "rm temp.txt"},
        final_text="done",
    )
    tool = RecordingTool()
    hooks = HookRegistry()
    hooks.register(HookEvent.PRE_TOOL_USE, lambda tool_call: None)
    loop = AgentLoop(provider=provider, tools=[tool], hooks=hooks)

    loop.run("remove temp")

    assert tool.calls == [{"command": "rm temp.txt"}]


def test_agent_loop_post_tool_hook_observes_tool_result():
    provider = FakeProvider.tool_then_text(
        tool_name="bash",
        tool_input={"command": "echo ok"},
        final_text="done",
    )
    tool = RecordingTool()
    observed = []
    hooks = HookRegistry()
    hooks.register(
        HookEvent.POST_TOOL_USE,
        lambda tool_call, result: observed.append((tool_call.name, result.content)),
    )
    loop = AgentLoop(provider=provider, tools=[tool], hooks=hooks)

    loop.run("echo")

    assert observed == [("bash", "executed")]


def test_agent_loop_user_prompt_submit_hook_receives_user_text():
    provider = FakeProvider([ModelResponse(final_text="done")])
    seen = []
    hooks = HookRegistry()
    hooks.register(HookEvent.USER_PROMPT_SUBMIT, seen.append)
    loop = AgentLoop(provider=provider, tools=[], hooks=hooks)

    loop.run("hello")

    assert seen == ["hello"]


def test_agent_loop_stop_hook_can_force_continuation_once():
    provider = FakeProvider([
        ModelResponse(final_text="first stop"),
        ModelResponse(final_text="done"),
    ])
    calls = []

    def stop_once(messages, response):
        calls.append(response.final_text)
        if len(calls) == 1:
            return "continue after stop hook"
        return None

    hooks = HookRegistry()
    hooks.register(HookEvent.STOP, stop_once)
    loop = AgentLoop(provider=provider, tools=[], hooks=hooks)

    result = loop.run("start")

    assert result.final_text == "done"
    assert calls == ["first stop", "done"]
    assert provider.messages_seen[-1] == {
        "role": "user",
        "content": "continue after stop hook",
    }


def test_agent_loop_injects_todo_reminder_after_three_tool_rounds():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "one"})
        ]),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_2", name="echo", input={"text": "two"})
        ]),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_3", name="echo", input={"text": "three"})
        ]),
        ModelResponse(final_text="done"),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool()])

    result = loop.run("do several steps")

    assert result.final_text == "done"
    assert provider.messages_seen[-1] == {
        "role": "user",
        "content": "<reminder>Update your todos.</reminder>",
    }


def test_agent_loop_resets_todo_reminder_counter_after_todo_write():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "one"})
        ]),
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_fake_2",
                name="todo_write",
                input={
                    "todos": [
                        {"content": "Plan", "status": "completed"},
                        {"content": "Continue", "status": "in_progress"},
                    ]
                },
            )
        ]),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_3", name="echo", input={"text": "two"})
        ]),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_4", name="echo", input={"text": "three"})
        ]),
        ModelResponse(final_text="done"),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool(), TodoWriteTool()])

    result = loop.run("do several steps")

    assert result.final_text == "done"
    assert all(
        message["content"] != "<reminder>Update your todos.</reminder>"
        for message in provider.messages_seen
    )


def test_agent_loop_requires_todo_write_before_other_tools_for_multistep_tasks():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_fake_1",
                name="bash",
                input={"command": "python s05_demo_test.py"},
            )
        ]),
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_fake_2",
                name="todo_write",
                input={
                    "todos": [
                        {"content": "Create demo file", "status": "pending"},
                        {"content": "Run tests", "status": "pending"},
                    ]
                },
            )
        ]),
        ModelResponse(final_text="done"),
    ])
    tool = RecordingTool()
    loop = AgentLoop(provider=provider, tools=[tool, TodoWriteTool()])

    result = loop.run("Create a file, then run tests")

    assert result.final_text == "done"
    assert tool.calls == []
    assert any(
        isinstance(message["content"], list)
        and message["content"]
        and message["content"][0]["is_error"] is True
        and "todo_write required" in message["content"][0]["content"]
        for message in provider.messages_seen
    )


def test_agent_loop_stops_when_max_turns_is_reached():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "loop"})
        ]),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool()])

    result = loop.run("loop forever", max_turns=1)

    assert "max turns" in result.final_text.lower()

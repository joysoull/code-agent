from my_agent.core.hooks import HookEvent, HookRegistry
from my_agent.core.loop import AgentLoop
from my_agent.core.messages import ModelResponse, ToolCall
from my_agent.core.recovery import CONTINUATION_PROMPT, RecoveryConfig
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


def test_agent_loop_reuses_persistent_history_between_user_prompts():
    provider = FakeProvider([
        ModelResponse(final_text="first"),
        ModelResponse(final_text="second"),
    ])
    loop = AgentLoop(provider=provider, tools=[])
    history = []

    first = loop.run("first prompt", messages=history)
    assert first.final_text == "first"
    assert history == [
        {"role": "user", "content": "first prompt"},
        {"role": "assistant", "content": []},
    ]

    second = loop.run("second prompt", messages=history)

    assert second.final_text == "second"
    assert provider.messages_seen == [
        {"role": "user", "content": "first prompt"},
        {"role": "assistant", "content": []},
        {"role": "user", "content": "second prompt"},
    ]
    assert history == [
        {"role": "user", "content": "first prompt"},
        {"role": "assistant", "content": []},
        {"role": "user", "content": "second prompt"},
        {"role": "assistant", "content": []},
    ]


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


def test_agent_loop_todo_reminder_counter_persists_between_user_prompts():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "one"})
        ]),
        ModelResponse(final_text="first done"),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_2", name="echo", input={"text": "two"})
        ]),
        ModelResponse(final_text="second done"),
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_3", name="echo", input={"text": "three"})
        ]),
        ModelResponse(final_text="third done"),
        ModelResponse(final_text="fourth done"),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool()])
    history = []

    loop.run("first", messages=history)
    loop.run("second", messages=history)
    result = loop.run("third", messages=history)

    assert result.final_text == "third done"
    assert provider.messages_seen[-1] == {
        "role": "user",
        "content": "<reminder>Update your todos.</reminder>",
    }


def test_agent_loop_allows_non_todo_tool_first_for_multistep_tasks():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(
                id="toolu_fake_1",
                name="bash",
                input={"command": "python s05_demo_test.py"},
            )
        ]),
        ModelResponse(final_text="done"),
    ])
    tool = RecordingTool()
    loop = AgentLoop(provider=provider, tools=[tool, TodoWriteTool()])

    result = loop.run("Create a file, then run tests")

    assert result.final_text == "done"
    assert tool.calls == [{"command": "python s05_demo_test.py"}]
    assert all(
        not (
            isinstance(message["content"], list)
            and message["content"]
            and "todo_write required" in str(message["content"][0].get("content", ""))
        )
        for message in provider.messages_seen
    )


def test_fake_provider_records_system_context():
    provider = FakeProvider([ModelResponse(final_text="done")])

    provider.create_message(
        [{"role": "user", "content": "hello"}],
        [],
        system_context="memory context",
    )

    assert provider.system_contexts_seen == ["memory context"]


def test_agent_loop_stops_when_max_turns_is_reached():
    provider = FakeProvider([
        ModelResponse(tool_calls=[
            ToolCall(id="toolu_fake_1", name="echo", input={"text": "loop"})
        ]),
    ])
    loop = AgentLoop(provider=provider, tools=[EchoTool()])

    result = loop.run("loop forever", max_turns=1)

    assert "max turns" in result.final_text.lower()


class PromptTooLongProvider:
    def __init__(self):
        self.calls = 0
        self.messages_seen = []

    def create_message(
        self,
        messages,
        tools,
        system_context="",
        max_tokens=8000,
        model=None,
    ):
        self.calls += 1
        self.messages_seen = [dict(message) for message in messages]
        if self.calls == 1:
            raise RuntimeError("prompt_too_long")
        return ModelResponse(final_text="done")


class AlwaysPromptTooLongProvider:
    def create_message(
        self,
        messages,
        tools,
        system_context="",
        max_tokens=8000,
        model=None,
    ):
        raise RuntimeError("prompt_too_long")


class RecordingCompaction:
    def __init__(self, append_preprocessed: bool = False):
        self.append_preprocessed = append_preprocessed
        self.preprocess_calls = 0
        self.compact_calls = []
        self.reactive_calls = 0
        self.reactive_retries = 0

    def preprocess(self, messages):
        self.preprocess_calls += 1
        if self.append_preprocessed:
            return [*messages, {"role": "user", "content": "preprocessed"}]
        return messages

    def compact_history(self, messages, focus=""):
        self.compact_calls.append(focus)
        return [{"role": "user", "content": "[Compacted]\n\nsummary"}]

    def reactive_compact(self, messages):
        self.reactive_calls += 1
        return [{"role": "user", "content": "[Reactive compact]\n\nsummary"}]

    def can_reactive_retry(self):
        return self.reactive_retries < 1

    def record_reactive_retry(self):
        self.reactive_retries += 1

    def reset_reactive_retries(self):
        self.reactive_retries = 0

    def is_prompt_too_long(self, exc):
        return "prompt_too_long" in str(exc)


def test_agent_loop_runs_compaction_before_provider_call():
    provider = FakeProvider([ModelResponse(final_text="done")])
    compaction = RecordingCompaction(append_preprocessed=True)
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    result = loop.run("hello")

    assert result.final_text == "done"
    assert compaction.preprocess_calls == 1
    assert provider.messages_seen[-1] == {"role": "user", "content": "preprocessed"}


def test_agent_loop_compact_tool_triggers_history_compaction():
    provider = FakeProvider([
        ModelResponse(
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_compact",
                    "name": "compact",
                    "input": {"focus": "bug"},
                }
            ],
            tool_calls=[
                ToolCall(id="toolu_compact", name="compact", input={"focus": "bug"})
            ],
        ),
        ModelResponse(final_text="done"),
    ])
    compaction = RecordingCompaction()
    loop = AgentLoop(
        provider=provider,
        tools=[StaticTool(name="compact", content="<compact requested>")],
        compaction=compaction,
    )

    result = loop.run("please compact")

    assert result.final_text == "done"
    assert compaction.compact_calls == ["bug"]
    assert provider.messages_seen == [
        {"role": "user", "content": "[Compacted]\n\nsummary"},
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_compact",
                    "content": "[Compacted. Conversation history has been summarized.]",
                    "is_error": False,
                }
            ],
        },
    ]


def test_agent_loop_reactive_compacts_and_retries_prompt_too_long():
    provider = PromptTooLongProvider()
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    result = loop.run("large context")

    assert result.final_text == "done"
    assert provider.calls == 2
    assert compaction.reactive_calls == 1
    assert provider.messages_seen == [
        {"role": "user", "content": "[Reactive compact]\n\nsummary"}
    ]


def test_agent_loop_reraises_prompt_too_long_after_reactive_retry_limit():
    provider = AlwaysPromptTooLongProvider()
    compaction = RecordingCompaction()
    loop = AgentLoop(provider=provider, tools=[], compaction=compaction)

    try:
        loop.run("large context")
    except RuntimeError as exc:
        assert "prompt_too_long" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError")
    assert compaction.reactive_calls == 1


class RecordingMemory:
    def __init__(self, loaded: str = "", system: str = "memory system"):
        self.loaded = loaded
        self.system = system
        self.load_calls = []
        self.extract_calls = []
        self.consolidate_calls = 0

    def load_memories(self, messages):
        self.load_calls.append([dict(message) for message in messages])
        return self.loaded

    def system_memory_section(self):
        return self.system

    def extract_memories(self, messages):
        self.extract_calls.append([dict(message) for message in messages])
        return 0

    def consolidate_memories(self):
        self.consolidate_calls += 1
        return None


def test_agent_loop_injects_memory_into_request_copy_only():
    provider = FakeProvider([ModelResponse(final_text="done")])
    memory = RecordingMemory(loaded="<relevant_memories>\nUse pytest.\n</relevant_memories>")
    history = []
    loop = AgentLoop(provider=provider, tools=[], memory=memory)

    result = loop.run("write a test", messages=history)

    assert result.final_text == "done"
    assert provider.messages_seen[0]["content"] == (
        "<relevant_memories>\nUse pytest.\n</relevant_memories>\n\n"
        "write a test"
    )
    assert history[0] == {"role": "user", "content": "write a test"}
    assert "<relevant_memories>" not in history[0]["content"]


def test_agent_loop_passes_memory_system_context_to_provider():
    provider = FakeProvider([ModelResponse(final_text="done")])
    memory = RecordingMemory(system="Memories available:\n- [Python](python.md) - Python style")
    loop = AgentLoop(provider=provider, tools=[], memory=memory)

    loop.run("hello")

    assert provider.system_contexts_seen == [
        "Memories available:\n- [Python](python.md) - Python style"
    ]


def test_agent_loop_extracts_from_pre_compaction_snapshot_on_final_stop():
    provider = FakeProvider([ModelResponse(final_text="done")])
    memory = RecordingMemory()
    compaction = RecordingCompaction(append_preprocessed=True)
    loop = AgentLoop(
        provider=provider,
        tools=[],
        compaction=compaction,
        memory=memory,
    )

    loop.run("remember my shell preference")

    assert provider.messages_seen[-1] == {"role": "user", "content": "preprocessed"}
    assert memory.extract_calls == [[
        {"role": "user", "content": "remember my shell preference"}
    ]]
    assert memory.consolidate_calls == 1


def test_agent_loop_skips_memory_injection_when_compaction_replaces_current_turn():
    class ReplacingCompaction(RecordingCompaction):
        def preprocess(self, messages):
            self.preprocess_calls += 1
            return [{"role": "user", "content": "[Compacted]\n\nsummary"}]

    provider = FakeProvider([ModelResponse(final_text="done")])
    memory = RecordingMemory(loaded="<relevant_memories>\nUse pytest.\n</relevant_memories>")
    compaction = ReplacingCompaction()
    loop = AgentLoop(
        provider=provider,
        tools=[],
        compaction=compaction,
        memory=memory,
    )

    loop.run("write a test")

    assert provider.messages_seen == [
        {"role": "user", "content": "[Compacted]\n\nsummary"},
    ]


class RecordingSystemPrompt:
    def __init__(self):
        self.update_lengths = []
        self.contexts_seen = []

    def update_context(self, messages=None):
        length = len(messages or [])
        self.update_lengths.append(length)
        return {"message_count": length}

    def get_system_prompt(self, context):
        self.contexts_seen.append(context)
        return f"prompt:{context['message_count']}"


def test_agent_loop_passes_system_prompt_manager_context_to_provider():
    provider = FakeProvider([ModelResponse(final_text="done")])
    prompt = RecordingSystemPrompt()
    loop = AgentLoop(provider=provider, tools=[], system_prompt=prompt)

    loop.run("hello")

    assert prompt.update_lengths == [1]
    assert provider.system_contexts_seen == ["prompt:1"]


def test_agent_loop_refreshes_system_prompt_after_tool_round():
    provider = FakeProvider.tool_then_text(
        tool_name="echo",
        tool_input={"text": "hello"},
        final_text="done",
    )
    prompt = RecordingSystemPrompt()
    loop = AgentLoop(provider=provider, tools=[EchoTool()], system_prompt=prompt)

    loop.run("say hello")

    assert prompt.update_lengths == [1, 3]
    assert provider.system_contexts_seen == ["prompt:1", "prompt:3"]


class RecordingRequestProvider:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create_message(
        self,
        messages,
        tools,
        system_context="",
        max_tokens=8000,
        model=None,
    ):
        self.calls.append({
            "messages": [dict(message) for message in messages],
            "max_tokens": max_tokens,
            "model": model,
            "system_context": system_context,
        })
        if not self._responses:
            raise AssertionError("RecordingRequestProvider has no responses left")
        next_response = self._responses.pop(0)
        if isinstance(next_response, BaseException):
            raise next_response
        return next_response


def test_agent_loop_escalates_max_tokens_without_appending_truncated_output():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "partial"}],
            final_text="partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "done"
    assert [call["max_tokens"] for call in provider.calls] == [8000, 64000]
    assert provider.calls[1]["messages"] == [
        {"role": "user", "content": "write a long answer"}
    ]


def test_agent_loop_max_token_escalation_does_not_count_as_model_turn():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "partial"}],
            final_text="partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer", max_turns=1)

    assert result.final_text == "done"
    assert [call["max_tokens"] for call in provider.calls] == [8000, 64000]


def test_agent_loop_continues_after_escalated_max_tokens():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "first partial"}],
            final_text="first partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "second partial"}],
            final_text="second partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "done"
    assert provider.calls[2]["messages"][-2:] == [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "second partial"}],
        },
        {"role": "user", "content": CONTINUATION_PROMPT},
    ]


def test_agent_loop_stops_after_continuation_limit_for_max_tokens():
    provider = RecordingRequestProvider([
        ModelResponse(
            content=[{"type": "text", "text": "first partial"}],
            final_text="first partial",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 1"}],
            final_text="partial 1",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 2"}],
            final_text="partial 2",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 3"}],
            final_text="partial 3",
            stop_reason="max_tokens",
        ),
        ModelResponse(
            content=[{"type": "text", "text": "partial 4"}],
            final_text="partial 4",
            stop_reason="max_tokens",
        ),
    ])
    loop = AgentLoop(provider=provider, tools=[])

    result = loop.run("write a long answer")

    assert result.final_text == "partial 4"
    assert len(provider.calls) == 5


def test_agent_loop_retries_transient_rate_limit_errors():
    sleeps = []
    provider = RecordingRequestProvider([
        RuntimeError("HTTP 429 rate limit"),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(
        provider=provider,
        tools=[],
        recovery=RecoveryConfig(
            sleep=sleeps.append,
            random_uniform=lambda low, high: 0,
        ),
    )

    result = loop.run("hello")

    assert result.final_text == "done"
    assert len(provider.calls) == 2
    assert sleeps == [0.5]


def test_agent_loop_switches_to_fallback_model_after_overloads():
    sleeps = []
    provider = RecordingRequestProvider([
        RuntimeError("HTTP 529 overloaded"),
        RuntimeError("HTTP 529 overloaded"),
        RuntimeError("HTTP 529 overloaded"),
        ModelResponse(final_text="done", stop_reason="end_turn"),
    ])
    loop = AgentLoop(
        provider=provider,
        tools=[],
        recovery=RecoveryConfig(
            fallback_model="fallback-model",
            sleep=sleeps.append,
            random_uniform=lambda low, high: 0,
        ),
    )

    result = loop.run("hello")

    assert result.final_text == "done"
    assert [call["model"] for call in provider.calls] == [
        None,
        None,
        None,
        "fallback-model",
    ]
    assert sleeps == [0.5, 1.0, 2.0]

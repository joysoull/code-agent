from my_agent.core.hooks import HookEvent, HookRegistry


def test_hook_registry_runs_callbacks_in_order_until_blocked():
    calls = []
    hooks = HookRegistry()

    hooks.register(HookEvent.PRE_TOOL_USE, lambda value: calls.append(("first", value)))
    hooks.register(HookEvent.PRE_TOOL_USE, lambda value: "blocked")
    hooks.register(HookEvent.PRE_TOOL_USE, lambda value: calls.append(("third", value)))

    result = hooks.trigger(HookEvent.PRE_TOOL_USE, "tool")

    assert result == "blocked"
    assert calls == [("first", "tool")]


def test_hook_registry_returns_none_when_no_hook_blocks():
    hooks = HookRegistry()
    hooks.register(HookEvent.POST_TOOL_USE, lambda *_: None)

    assert hooks.trigger(HookEvent.POST_TOOL_USE, "tool", "result") is None

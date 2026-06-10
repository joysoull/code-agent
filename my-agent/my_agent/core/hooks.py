from enum import Enum
from typing import Any, Callable, Dict, List


class HookEvent(Enum):
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    STOP = "Stop"


HookCallback = Callable[..., Any]


class HookRegistry:
    def __init__(self):
        self._callbacks: Dict[HookEvent, List[HookCallback]] = {
            event: []
            for event in HookEvent
        }

    def register(self, event: HookEvent, callback: HookCallback) -> None:
        self._callbacks[event].append(callback)

    def trigger(self, event: HookEvent, *args: Any) -> Any:
        for callback in self._callbacks[event]:
            result = callback(*args)
            if result is not None:
                return result
        return None

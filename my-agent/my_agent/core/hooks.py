from enum import Enum
from typing import Any, Callable, Dict, List


class HookEvent(Enum):
    # 四个事件覆盖一次 agent run 的关键阶段：输入、工具前、工具后、停止前。
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    STOP = "Stop"


HookCallback = Callable[..., Any]


class HookRegistry:
    def __init__(self):
        # 每个事件保留独立回调链，注册顺序就是执行顺序。
        self._callbacks: Dict[HookEvent, List[HookCallback]] = {
            event: []
            for event in HookEvent
        }

    def register(self, event: HookEvent, callback: HookCallback) -> None:
        self._callbacks[event].append(callback)

    def trigger(self, event: HookEvent, *args: Any) -> Any:
        for callback in self._callbacks[event]:
            result = callback(*args)
            # 非 None 表示 hook 要拦截当前流程；具体含义由触发点解释。
            if result is not None:
                return result
        return None

from enum import Enum
from typing import Any, Callable, Dict, List


class HookEvent(Enum):
    """Agent 生命周期中的四个关键事件点。

    设计意图：
    用枚举替代裸字符串，避免事件名拼写错误，并在类型系统中提供自动补全与检查。

    各阶段含义：
    - USER_PROMPT_SUBMIT: 用户输入刚进入循环，尚未追加到消息历史。
    - PRE_TOOL_USE:       模型已发出 tool_call，但工具尚未执行；hook 可拦截并替代结果。
    - POST_TOOL_USE:      工具已执行完毕，结果已生成；hook 可用于日志、副作用或修改结果。
    - STOP:               模型本轮未请求工具，即将返回最终答案；hook 可强制继续循环（如追加提示）。
    """
    USER_PROMPT_SUBMIT = "UserPromptSubmit"
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    STOP = "Stop"


HookCallback = Callable[..., Any]


class HookRegistry:
    """轻量级事件钩子注册表，支持在 Agent 关键节点插入自定义逻辑。

    职责：
    - 为每个 HookEvent 维护一条独立的回调链。
    - 按注册顺序串行触发回调；若某个回调返回非 None，则立即终止后续回调并返回该值。

    关键设计：
    - "返回非 None 即拦截" 的约定让 PRE_TOOL_USE 钩子可以阻止工具执行（如权限校验），
      也让 STOP 钩子可以强制循环继续（如返回提示字符串）。
    - 回调签名使用 *args 透传，保持注册表本身与具体事件参数解耦。
    """

    def __init__(self):
        """初始化空回调链，为每个 HookEvent 预分配空列表以保证注册安全。"""
        self._callbacks: Dict[HookEvent, List[HookCallback]] = {
            event: []
            for event in HookEvent
        }

    def register(self, event: HookEvent, callback: HookCallback) -> None:
        """将回调函数注册到指定事件链尾部。

        参数：
            event:    要监听的生命周期事件。
            callback: 回调函数；触发时按注册顺序调用。

        注意：
        同一回调可被重复注册，触发时也会被执行多次。
        """
        self._callbacks[event].append(callback)

    def trigger(self, event: HookEvent, *args: Any) -> Any:
        """触发指定事件的所有回调，直到某个回调返回非 None。

        参数：
            event: 要触发的事件。
            *args: 透传给回调的位置参数。

        返回：
            第一个返回非 None 的回调结果；若全部返回 None，则返回 None。

        语义约定：
        - PRE_TOOL_USE: 返回 ToolResult 或任意非 None 值表示拦截工具执行。
        - STOP:         返回字符串表示强制追加一条 user 消息，继续循环。
        - 其余事件:     通常返回 None，仅用于副作用（日志、监控等）。
        """
        for callback in self._callbacks[event]:
            result = callback(*args)
            if result is not None:
                return result
        return None

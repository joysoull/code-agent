from my_agent.core.compaction import COMPACT_TOOL_RESULT
from my_agent.tools.base import ToolResult


class CompactTool:
    """上下文压缩工具，供模型主动触发对话历史的摘要压缩。

    设计要点：
    - 该工具本身不执行压缩逻辑，仅返回一个特殊标记（COMPACT_TOOL_RESULT）。
    - AgentLoop 在检测到 tool_result 内容为该标记后，会调用 CompactionManager
      对当前消息历史执行 compact_history() 或 reactive_compact()，从而释放上下文空间。
    - 支持可选的 focus 参数，允许模型提示摘要侧重的主题；该参数由 AgentLoop
      透传给 CompactionManager，最终进入 summarize_history() 的提示词中。
    - 这种"标记+循环拦截"的架构把压缩策略与工具接口解耦，便于后续扩展更多压缩层。
    """

    name = "compact"
    description = "Summarize earlier conversation to free context space."
    input_schema = {
        "type": "object",
        "properties": {"focus": {"type": "string"}},
    }

    def run(self, input_data: dict) -> ToolResult:
        """返回固定的压缩请求标记，由 AgentLoop 拦截并触发实际压缩流程。

        Args:
            input_data: 可选包含 "focus" 字段，用于引导摘要侧重方向；
                        但具体处理由调用方（AgentLoop）负责，本方法仅返回标记。

        Returns:
            ToolResult: content 恒为 COMPACT_TOOL_RESULT，is_error=False。
        """
        return ToolResult(content=COMPACT_TOOL_RESULT)

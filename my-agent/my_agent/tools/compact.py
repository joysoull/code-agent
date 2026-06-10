from my_agent.core.compaction import COMPACT_TOOL_RESULT
from my_agent.tools.base import ToolResult


class CompactTool:
    name = "compact"
    description = "Summarize earlier conversation to free context space."
    input_schema = {
        "type": "object",
        "properties": {"focus": {"type": "string"}},
    }

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=COMPACT_TOOL_RESULT)

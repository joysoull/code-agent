from my_agent.core.compaction import COMPACT_TOOL_RESULT
from my_agent.tools.compact import CompactTool


def test_compact_tool_returns_compact_marker():
    tool = CompactTool()

    result = tool.run({"focus": "current bug"})

    assert tool.name == "compact"
    assert tool.input_schema["properties"]["focus"]["type"] == "string"
    assert result.content == COMPACT_TOOL_RESULT
    assert result.is_error is False

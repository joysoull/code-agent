import pytest

from my_agent.tools.base import ToolResult
from my_agent.tools.registry import ToolRegistry


class UpperTool:
    name = "upper"
    description = "Uppercase text."
    input_schema = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, input_data: dict) -> ToolResult:
        return ToolResult(content=input_data["text"].upper())


def test_tool_registry_builds_model_tool_definitions():
    registry = ToolRegistry([UpperTool()])

    assert registry.definitions() == [{
        "name": "upper",
        "description": "Uppercase text.",
        "input_schema": UpperTool.input_schema,
    }]


def test_tool_registry_dispatches_by_name():
    registry = ToolRegistry([UpperTool()])

    result = registry.run("upper", {"text": "hello"})

    assert result == ToolResult(content="HELLO")


def test_tool_registry_returns_error_for_unknown_tool():
    registry = ToolRegistry([UpperTool()])

    result = registry.run("missing", {})

    assert result.is_error is True
    assert "unknown tool" in result.content.lower()


def test_tool_registry_rejects_duplicate_names():
    with pytest.raises(ValueError, match="Duplicate tool name"):
        ToolRegistry([UpperTool(), UpperTool()])

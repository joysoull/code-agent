from my_agent.core.skills import SkillRegistry
from my_agent.tools.base import ToolResult


class LoadSkillTool:
    name = "load_skill"
    description = "Load the full content of a skill by name."
    input_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    def __init__(self, registry: SkillRegistry):
        self.registry = registry

    def run(self, input_data: dict) -> ToolResult:
        name = input_data.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolResult(content="Error: missing skill name", is_error=True)

        skill = self.registry.get(name.strip())
        if skill is None:
            return ToolResult(content=f"Error: skill not found: {name}", is_error=True)
        return ToolResult(content=skill.content)

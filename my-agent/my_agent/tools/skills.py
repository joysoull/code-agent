from my_agent.core.skills import SkillRegistry
from my_agent.tools.base import ToolResult


class LoadSkillTool:
    """Skill 加载工具，用于在运行时按名称检索并注入 skill 的完整内容。

    设计要点：
    - SkillRegistry 在 CLI 启动时从本地 skills/ 目录扫描并解析所有 skill 文件，
      建立名称到 Skill 对象的映射。
    - 系统提示词中会先向模型展示可用 skill 目录（skill_registry.catalog()），
      当任务需要某 skill 时，模型再显式调用 load_skill 获取完整内容。
    - 这种"目录+按需加载"的两级设计避免在每条请求中塞入全部 skill 内容，
      从而节省上下文窗口。
    """

    name = "load_skill"
    description = "Load the full content of a skill by name."
    input_schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }

    def __init__(self, registry: SkillRegistry):
        """初始化 LoadSkillTool。

        Args:
            registry: 已加载的 SkillRegistry 实例，提供 get(name) 查询接口。
        """
        self.registry = registry

    def run(self, input_data: dict) -> ToolResult:
        """根据输入的 name 从 SkillRegistry 中查找并返回对应 skill 的完整内容。

        校验规则：
        1. input_data["name"] 必须存在且为非空字符串。
        2. 名称在 registry 中必须存在（区分大小写，通常由 registry 决定）。

        Args:
            input_data: 包含 "name" 字段的字典。

        Returns:
            ToolResult: 成功时 content 为 skill 的完整文本；失败时 is_error=True，
            并附带具体错误原因（缺少名称或 skill 不存在）。
        """
        name = input_data.get("name")
        if not isinstance(name, str) or not name.strip():
            return ToolResult(content="Error: missing skill name", is_error=True)

        skill = self.registry.get(name.strip())
        if skill is None:
            return ToolResult(content=f"Error: skill not found: {name}", is_error=True)
        return ToolResult(content=skill.content)

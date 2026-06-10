from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Skill:
    """单个技能（Skill）的不可变数据载体。

    字段语义：
    - name:        技能唯一标识，用于在 SkillRegistry 中索引和向模型展示。
    - description: 一句话摘要，用于生成技能目录（catalog）并帮助模型判断何时使用该技能。
    - content:     完整技能文档（通常为 Markdown），包含详细指引、示例和约束。

    设计说明：
    使用 frozen dataclass 保证注册后不会被意外修改，从而确保技能目录和模型上下文的一致性。
    """
    name: str
    description: str
    content: str


def _unquote(value: str) -> str:
    """去除字符串首尾空白，并剥离成对单/双引号。

    用途：
    解析 YAML frontmatter 时，元数据值可能被引号包裹，需还原为裸字符串。

    边界：
    - 仅当首字符与尾字符相同且为 ' 或 " 时才去引号。
    - 长度不足 2 的字符串原样返回。
    """
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """从 Markdown 文本中提取 YAML frontmatter 元数据与正文。

    格式约定：
    - frontmatter 以 --- 开始，以第二个 --- 结束。
    - 中间每行应为 key: value 形式；忽略空行与 # 注释行。
    - value 会经过 _unquote 处理。

    容错：
    - 若首行不是 ---，或找不到闭合的 ---，则返回空元数据和原始文本。
    - 不校验 YAML 语法，仅做简单行级解析，因此不支持嵌套结构。
    """
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    closing_index: Optional[int] = None
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            closing_index = index
            break
    if closing_index is None:
        return {}, text

    metadata: dict[str, str] = {}
    for line in lines[1:closing_index]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        metadata[key.strip()] = _unquote(value)
    body = "\n".join(lines[closing_index + 1:]).strip()
    return metadata, body


def _description_from_body(body: str) -> str:
    """从正文中提取第一个非空行作为描述。

    处理：
    - 去除行首的 Markdown 标题符号 # 及其后空格。
    - 若正文全空，返回空字符串。

    用途：
    当 frontmatter 未显式提供 description 时，回退到正文首行作为技能摘要。
    """
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.lstrip("#").strip()
    return ""


class SkillRegistry:
    """技能注册表：管理从目录加载的 Skill 集合，提供查询与目录生成。

    职责：
    - 从文件系统目录批量解析 SKILL.md 并构建 Skill 对象。
    - 保证技能名唯一，重复时立即抛 ValueError。
    - 生成 Markdown 格式的技能目录，供系统提示词注入模型上下文。

    关键设计：
    - 采用惰性加载（from_directory 在调用时扫描），启动时无文件监控开销。
    - 子目录名作为 name 回退，确保即使 frontmatter 缺失也能正常注册。
    """

    def __init__(self, skills: list[Skill]):
        """初始化注册表。

        参数：
            skills: 技能对象列表；若存在同名技能会抛出 ValueError。
        """
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise ValueError(f"Duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    @classmethod
    def from_directory(cls, skills_dir: Path) -> "SkillRegistry":
        """扫描目录下的所有子目录，解析其中的 SKILL.md 构建注册表。

        参数：
            skills_dir: 技能根目录，预期结构为 skills_dir/{skill_name}/SKILL.md。

        处理逻辑：
        1. 遍历 skills_dir 下所有子目录（按字母排序，保证输出稳定）。
        2. 仅当子目录内存在 SKILL.md 时才解析。
        3. 读取文件内容，提取 frontmatter 元数据。
        4. name 优先级：frontmatter["name"] > 子目录名。
        5. description 优先级：frontmatter["description"] > 正文首行 > 全文首行。

        容错：
        - skills_dir 不存在或不是目录时返回空注册表。
        - 单个文件解析失败不会阻断其他技能加载（当前实现中由调用方捕获）。
        """
        skills: list[Skill] = []
        if not skills_dir.is_dir():
            return cls(skills)

        for child in sorted(skills_dir.iterdir()):
            manifest = child / "SKILL.md"
            if not child.is_dir() or not manifest.exists():
                continue

            content = manifest.read_text(encoding="utf-8")
            metadata, body = _parse_frontmatter(content)
            name = metadata.get("name") or child.name
            description = (
                metadata.get("description")
                or _description_from_body(body)
                or _description_from_body(content)
            )
            skills.append(Skill(name=name, description=description, content=content))
        return cls(skills)

    def get(self, name: str) -> Optional[Skill]:
        """按名称获取单个技能。

        返回：
            对应的 Skill 对象；不存在时返回 None。
        """
        return self._skills.get(name)

    def catalog(self) -> str:
        """生成 Markdown 格式的技能目录。

        返回：
            每个技能一行，格式为 "- **name**: description"；
            若无技能则返回 "(no skills found)"。

        用途：
            将目录注入系统提示词，让模型知道当前可用技能及其用途。
        """
        if not self._skills:
            return "(no skills found)"
        return "\n".join(
            f"- **{skill.name}**: {skill.description}"
            for skill in self._skills.values()
        )

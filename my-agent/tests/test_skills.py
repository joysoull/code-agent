from my_agent.core.skills import SkillRegistry
from my_agent.tools.base import ToolResult
from my_agent.tools.skills import LoadSkillTool


def write_skill(root, directory: str, content: str) -> None:
    skill_dir = root / directory
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")


def test_skill_registry_scans_manifest_metadata(tmp_path):
    write_skill(
        tmp_path,
        "code-review",
        "---\nname: code-review\ndescription: Review code for bugs.\n---\n# Body\n",
    )

    registry = SkillRegistry.from_directory(tmp_path)

    assert registry.catalog() == "- **code-review**: Review code for bugs."


def test_skill_registry_falls_back_to_directory_name_and_heading(tmp_path):
    write_skill(tmp_path, "python-style", "# Python Style\nKeep functions small.\n")

    registry = SkillRegistry.from_directory(tmp_path)

    assert registry.catalog() == "- **python-style**: Python Style"


def test_skill_registry_treats_non_directory_skills_path_as_empty(tmp_path):
    skills_path = tmp_path / "skills"
    skills_path.write_text("not a directory", encoding="utf-8")

    registry = SkillRegistry.from_directory(skills_path)

    assert registry.catalog() == "(no skills found)"


def test_load_skill_tool_returns_full_manifest_content(tmp_path):
    content = "---\nname: code-review\ndescription: Review code.\n---\nCheck behavior."
    write_skill(tmp_path, "code-review", content)
    tool = LoadSkillTool(SkillRegistry.from_directory(tmp_path))

    result = tool.run({"name": "code-review"})

    assert result == ToolResult(content=content)


def test_load_skill_tool_rejects_unknown_skill(tmp_path):
    tool = LoadSkillTool(SkillRegistry.from_directory(tmp_path))

    result = tool.run({"name": "missing"})

    assert result.is_error is True
    assert "skill not found" in result.content.lower()

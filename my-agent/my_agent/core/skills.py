from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    content: str


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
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
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.lstrip("#").strip()
    return ""


class SkillRegistry:
    def __init__(self, skills: list[Skill]):
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise ValueError(f"Duplicate skill name: {skill.name}")
            self._skills[skill.name] = skill

    @classmethod
    def from_directory(cls, skills_dir: Path) -> "SkillRegistry":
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
        return self._skills.get(name)

    def catalog(self) -> str:
        if not self._skills:
            return "(no skills found)"
        return "\n".join(
            f"- **{skill.name}**: {skill.description}"
            for skill in self._skills.values()
        )

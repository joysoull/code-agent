from pathlib import Path
from typing import Any, Union

from my_agent.tools.base import ToolResult


def safe_path(root: Union[str, Path], path: str) -> Path:
    root_path = Path(root).resolve()
    target = (root_path / path).resolve()
    try:
        target.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {path}") from exc
    return target


class ReadFileTool:
    name = "read_file"
    description = "Read file contents."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "limit": {"type": "integer"},
        },
        "required": ["path"],
    }

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            path = safe_path(self.root, str(input_data["path"]))
            limit = input_data.get("limit")
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if isinstance(limit, int) and limit >= 0 and limit < len(lines):
                remaining = len(lines) - limit
                lines = lines[:limit] + [f"... ({remaining} more lines)"]
            return ToolResult(content="\n".join(lines))
        except Exception as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)


class WriteFileTool:
    name = "write_file"
    description = "Write content to a file."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
        },
        "required": ["path", "content"],
    }

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            path = safe_path(self.root, str(input_data["path"]))
            content = str(input_data["content"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return ToolResult(content=f"Wrote {len(content)} bytes to {input_data['path']}")
        except Exception as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)


class EditFileTool:
    name = "edit_file"
    description = "Replace exact text in a file once."
    input_schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
        },
        "required": ["path", "old_text", "new_text"],
    }

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            path = safe_path(self.root, str(input_data["path"]))
            old_text = str(input_data["old_text"])
            new_text = str(input_data["new_text"])
            text = path.read_text(encoding="utf-8", errors="replace")
            if old_text not in text:
                return ToolResult(
                    content=f"Error: text not found in {input_data['path']}",
                    is_error=True,
                )
            path.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
            return ToolResult(content=f"Edited {input_data['path']}")
        except Exception as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)


class GlobTool:
    name = "glob"
    description = "Find files matching a glob pattern."
    input_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}},
        "required": ["pattern"],
    }

    def __init__(self, root: Union[str, Path]):
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        try:
            root = self.root.resolve()
            pattern = str(input_data["pattern"])
            matches: list[str] = []
            for matched_path in root.glob(pattern):
                relative = matched_path.resolve().relative_to(root).as_posix()
                # glob 结果也必须重新过一次路径边界，防止模式绕出工作区。
                safe_path(root, relative)
                matches.append(relative)
            return ToolResult(content="\n".join(sorted(matches)) or "(no matches)")
        except Exception as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)

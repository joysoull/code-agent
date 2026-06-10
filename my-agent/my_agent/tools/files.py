"""文件系统工具集：提供受控的文件读写与检索能力。

安全边界：
- 所有涉及路径的操作必须经过 safe_path() 校验，防止 "../" 等路径穿越攻击。
- 工具实例化时绑定 root 工作区，任何请求只能在该工作区内执行，不能访问系统其他目录。
- Glob 匹配结果会二次校验，防止恶意 glob 模式（如 "../../etc/*"）绕出工作区。
"""

from pathlib import Path
from typing import Any, Union

from my_agent.tools.base import ToolResult


def safe_path(root: Union[str, Path], path: str) -> Path:
    """将用户传入的相对路径解析为绝对路径，并校验其不逃出工作区。

    解析策略：
    1. 先对 root 做 resolve() 得到规范化绝对路径。
    2. 将 path 与 root 拼接后再 resolve()，消除 ".." 等穿越符号。
    3. 使用 relative_to() 检查目标路径是否仍在 root 之下；若否，抛出 ValueError。

    Args:
        root: 允许访问的根工作区路径。
        path: 用户传入的相对路径字符串。

    Returns:
        Path: 已解析并校验通过的绝对路径。

    Raises:
        ValueError: 若路径穿越出 root 工作区。
    """
    root_path = Path(root).resolve()
    target = (root_path / path).resolve()
    try:
        target.relative_to(root_path)
    except ValueError as exc:
        raise ValueError(f"Path escapes workspace: {path}") from exc
    return target


class ReadFileTool:
    """读取指定文件内容，支持可选的行数限制。

    安全边界：
    - 只能读取 root 工作区内的文件，禁止路径穿越。
    - 读取失败（如文件不存在、权限不足）会返回 is_error=True 的 ToolResult，不抛异常中断 loop。

    Attributes:
        name: "read_file"
        description: 向 LLM 说明此工具用于读取文件内容。
        input_schema: 接受 path（必填）与 limit（可选整数）参数。
    """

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
        """绑定工作区根目录。

        Args:
            root: 允许读取的根路径，所有 path 参数必须位于其下。
        """
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行文件读取。

        Args:
            input_data: 必须包含 "path"；可选 "limit" 用于限制返回前 N 行。

        Returns:
            ToolResult: 文件内容文本；若指定 limit 且文件更长，则在末尾附加省略提示。
        """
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
    """将内容写入指定文件，必要时自动创建父目录。

    安全边界：
    - 只能写入 root 工作区内的路径，禁止穿越到系统其他目录。
    - 若父目录不存在，自动递归创建，减少 LLM 额外调用 mkdir 的负担。
    - 写入失败返回错误结果，不抛异常。

    Attributes:
        name: "write_file"
        description: 向 LLM 说明此工具用于写文件。
        input_schema: 接受 path 与 content 两个必填字符串参数。
    """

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
        """绑定工作区根目录。

        Args:
            root: 允许写入的根路径。
        """
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行文件写入。

        Args:
            input_data: 包含 "path"（目标相对路径）与 "content"（写入内容）。

        Returns:
            ToolResult: 成功时返回写入字节数与路径提示。
        """
        try:
            path = safe_path(self.root, str(input_data["path"]))
            content = str(input_data["content"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            return ToolResult(content=f"Wrote {len(content)} bytes to {input_data['path']}")
        except Exception as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)


class EditFileTool:
    """在文件中执行单次精确文本替换（old_text → new_text）。

    安全边界：
    - 只能编辑 root 工作区内的文件。
    - 采用精确匹配而非正则，降低 LLM 误用风险；若 old_text 不存在，返回明确错误，避免静默失败。
    - 仅替换首次出现的位置，防止大面积意外修改。

    Attributes:
        name: "edit_file"
        description: 向 LLM 说明此工具用于精确替换文件中的文本。
        input_schema: 接受 path、old_text、new_text 三个必填参数。
    """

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
        """绑定工作区根目录。

        Args:
            root: 允许编辑的根路径。
        """
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行精确文本替换。

        Args:
            input_data: 包含 "path"、"old_text"、"new_text"。

        Returns:
            ToolResult: 成功时返回编辑确认；若 old_text 未找到，返回 is_error=True。
        """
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
    """基于 glob 模式在工作区内查找匹配的文件路径。

    安全边界：
    - 搜索范围严格限制在 root 工作区内。
    - 对 glob 返回的每条结果再次调用 safe_path() 校验，防止利用 "**/../../etc/*" 等模式绕出工作区。
    - 返回结果按字典序排列，便于 LLM 稳定阅读。

    Attributes:
        name: "glob"
        description: 向 LLM 说明此工具用于按模式查找文件。
        input_schema: 接受 pattern 一个必填字符串参数。
    """

    name = "glob"
    description = "Find files matching a glob pattern."
    input_schema = {
        "type": "object",
        "properties": {"pattern": {"type": "string"}},
        "required": ["pattern"],
    }

    def __init__(self, root: Union[str, Path]):
        """绑定工作区根目录。

        Args:
            root: 允许搜索的根路径。
        """
        self.root = Path(root)

    def run(self, input_data: dict[str, Any]) -> ToolResult:
        """执行 glob 搜索。

        Args:
            input_data: 包含 "pattern"（glob 模式字符串，如 "**/*.py"）。

        Returns:
            ToolResult: 匹配到的相对路径列表（以换行分隔）；若无匹配，返回 "(no matches)"。
        """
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

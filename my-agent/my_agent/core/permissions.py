from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Protocol, Union

from my_agent.core.messages import ToolCall
from my_agent.tools.base import ToolResult


class DecisionBehavior(Enum):
    """权限决策的三种可能行为。

    - ALLOW: 直接允许执行。
    - DENY:  硬拒绝，不允许任何人覆盖（如命中危险命令黑名单）。
    - ASK:   软拦截，需要经过 PermissionApprover 审批后才决定放行或拒绝。
    """
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True)
class PermissionDecision:
    """单次权限检查的结果。

    字段语义：
    - behavior: 决策行为（允许/拒绝/询问）。
    - reason:   决策原因，用于日志展示或向用户说明为何拦截。
    """
    behavior: DecisionBehavior
    reason: str = ""


class PermissionApprover(Protocol):
    """审批者协议：对 ASK 级别的权限请求做最终人工或自动裁决。

    实现说明：
    - AutoApprover 用于无人值守模式（CI、批处理）。
    - TerminalApprover 用于交互式终端，向用户展示工具调用详情并等待输入。
    """

    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        """判断是否批准本次工具调用。

        参数：
            tool_name: 请求调用的工具名。
            args:      工具参数字典。
            reason:    policy.check 给出的拦截原因。

        返回：
            True 表示用户/系统同意放行；False 表示拒绝。
        """
        ...


class AutoApprover:
    """自动审批器：根据初始化时的 allow 标志统一放行或拒绝所有 ASK 请求。

    适用场景：
    - 允许模式（allow=True）：测试环境或完全受信任的本地工作区。
    - 拒绝模式（allow=False）：安全敏感场景，默认拒绝一切需审批的操作。
    """

    def __init__(self, allow: bool):
        """参数 allow 为 True 时全部放行，False 时全部拒绝。"""
        self.allow = allow

    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        return self.allow


class TerminalApprover:
    """终端交互审批器：在标准输入输出上向用户展示工具调用并等待确认。

    关键细节：
    - 输入不区分大小写，仅 "y" 或 "yes" 视为同意，其余任何输入（含空回车）均视为拒绝。
    - 输出格式包含 reason、tool_name 和 args，确保用户能基于完整信息做决策。
    """

    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        print(f"\n[permission] {reason}")
        print(f"tool: {tool_name}({args})")
        choice = input("Allow? [y/N] ").strip().lower()
        return choice in {"y", "yes"}


class PermissionPolicy:
    """静态权限策略：基于工具名和参数内容做规则匹配，输出决策行为。

    职责：
    - 对 bash 命令维护黑名单（绝对禁止）和破坏性行为模式（需审批）。
    - 对 write_file/edit_file 检查目标路径是否越出工作区。
    - 未命中任何规则时默认 ALLOW。

    设计说明：
    - 黑名单使用 casefold() 做大小写不敏感匹配，防止通过大小写绕过。
    - 路径越界检查基于 resolve() + relative_to()，可防御 "../" 等路径遍历。
    """

    def __init__(self, workspace_root: Union[str, Path]):
        """参数 workspace_root 为工作区根目录，用于路径越界判断。"""
        self.workspace_root = Path(workspace_root).resolve()

    def check(self, tool_name: str, args: dict[str, Any]) -> PermissionDecision:
        """根据工具名和参数执行规则匹配。

        参数：
            tool_name: 工具名称。
            args:      模型生成的参数字典。

        返回：
            PermissionDecision，behavior 可能为 ALLOW / DENY / ASK。

        当前规则覆盖：
        - bash: 黑名单命中即 DENY；破坏性行为模式即 ASK。
        - write_file / edit_file: 路径在工作区外即 ASK。
        """
        if tool_name == "bash":
            command = str(args.get("command", ""))
            deny_reason = self._check_bash_deny_list(command)
            if deny_reason:
                return PermissionDecision(DecisionBehavior.DENY, deny_reason)
            if self._is_destructive_bash(command):
                return PermissionDecision(
                    DecisionBehavior.ASK,
                    "Potentially destructive bash command",
                )

        if tool_name in {"write_file", "edit_file"}:
            path = str(args.get("path", ""))
            if self._is_outside_workspace(path):
                return PermissionDecision(
                    DecisionBehavior.ASK,
                    "Writing outside workspace",
                )

        return PermissionDecision(DecisionBehavior.ALLOW)

    def _check_bash_deny_list(self, command: str) -> str:
        """检查命令是否命中绝对禁止的黑名单模式。

        返回：
            命中时返回具体原因字符串；未命中时返回空字符串。
        """
        normalized = command.casefold()
        deny_patterns = [
            "rm -rf /",
            "sudo",
            "shutdown",
            "reboot",
            "restart-computer",
            "stop-computer",
            "mkfs",
            "dd if=",
            "> /dev/sda",
            "> /dev/",
            "format ",
            "format.com",
            "diskpart",
            "bcdedit",
            "bootrec",
        ]
        for pattern in deny_patterns:
            if pattern in normalized:
                return f"Blocked by deny list: {pattern}"
        return ""

    def _is_destructive_bash(self, command: str) -> bool:
        """判断命令是否包含潜在破坏性操作（需人工确认）。

        注意：
        匹配模式包含尾部空格（如 "rm "），避免对子串误报（如 "rm_safe" 不会命中）。
        """
        normalized = command.casefold()
        destructive_patterns = [
            "rm ",
            "del ",
            "erase ",
            "rmdir /s",
            "rd /s",
            "remove-item",
            "remove item",
            "reg delete",
            "> /etc/",
            "chmod 777",
        ]
        return any(pattern in normalized for pattern in destructive_patterns)

    def _is_outside_workspace(self, path: str) -> bool:
        """判断给定相对路径是否解析到工作区之外。

        实现：
        将路径与工作区根拼接后 resolve()，再用 relative_to() 检查；
        若抛出 ValueError，说明目标在工作区外。

        边界：
        - 传入空字符串时等同于工作区根，不会越界。
        - 符号链接在 resolve() 后会被展开，因此也能正确识别跨区链接。
        """
        target = (self.workspace_root / path).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError:
            return True
        return False


class PermissionManager:
    """权限管理门面：组合策略（Policy）与审批者（Approver）完成完整权限检查。

    执行流程：
    1. 调用 policy.check 获取初步决策。
    2. 若为 ALLOW 或 DENY，直接返回。
    3. 若为 ASK，则交给 approver 做最终裁决； approver 同意则降级为 ALLOW，否则降级为 DENY。

    关键边界：
    - 硬拒绝（DENY）不会进入审批环节，确保黑名单命令无法被用户误点放行。
    """

    def __init__(self, policy: PermissionPolicy, approver: PermissionApprover):
        self.policy = policy
        self.approver = approver

    def check(self, tool_name: str, args: dict[str, Any]) -> PermissionDecision:
        """执行完整的权限检查与审批流程。

        参数：
            tool_name: 工具名称。
            args:      工具参数字典。

        返回：
            最终决策，behavior 只可能是 ALLOW 或 DENY（ASK 会被审批者消解）。
        """
        decision = self.policy.check(tool_name, args)
        if decision.behavior is not DecisionBehavior.ASK:
            return decision

        # 只有软规则命中才进入人工审批；硬拒绝不允许被覆盖。
        if self.approver.approve(tool_name, args, decision.reason):
            return PermissionDecision(DecisionBehavior.ALLOW, decision.reason)
        return PermissionDecision(
            DecisionBehavior.DENY,
            f"User rejected permission request: {decision.reason}",
        )


def permission_hook(manager: PermissionManager):
    """生成一个可用于 HookRegistry PRE_TOOL_USE 事件的拦截函数。

    作用：
    将 PermissionManager 的检查逻辑包装成 hook 回调，返回非 None 时阻止工具执行。

    返回：
        一个接收 ToolCall 的函数；若权限被拒绝，返回带 is_error=True 的 ToolResult，
        否则返回 None 表示放行。

    集成方式：
        hooks.register(HookEvent.PRE_TOOL_USE, permission_hook(manager))
    """
    def hook(tool_call: ToolCall) -> Optional[ToolResult]:
        decision = manager.check(tool_call.name, tool_call.input)
        if decision.behavior is DecisionBehavior.DENY:
            return ToolResult(
                content=f"Permission denied: {decision.reason}",
                is_error=True,
            )
        return None

    return hook

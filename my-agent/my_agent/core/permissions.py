from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Protocol, Union

from my_agent.core.messages import ToolCall
from my_agent.tools.base import ToolResult


class DecisionBehavior(Enum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


@dataclass(frozen=True)
class PermissionDecision:
    behavior: DecisionBehavior
    reason: str = ""


class PermissionApprover(Protocol):
    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        ...


class AutoApprover:
    def __init__(self, allow: bool):
        self.allow = allow

    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        return self.allow


class TerminalApprover:
    def approve(self, tool_name: str, args: dict[str, Any], reason: str) -> bool:
        print(f"\n[permission] {reason}")
        print(f"tool: {tool_name}({args})")
        choice = input("Allow? [y/N] ").strip().lower()
        return choice in {"y", "yes"}


class PermissionPolicy:
    def __init__(self, workspace_root: Union[str, Path]):
        self.workspace_root = Path(workspace_root).resolve()

    def check(self, tool_name: str, args: dict[str, Any]) -> PermissionDecision:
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
        target = (self.workspace_root / path).resolve()
        try:
            target.relative_to(self.workspace_root)
        except ValueError:
            return True
        return False


class PermissionManager:
    def __init__(self, policy: PermissionPolicy, approver: PermissionApprover):
        self.policy = policy
        self.approver = approver

    def check(self, tool_name: str, args: dict[str, Any]) -> PermissionDecision:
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
    def hook(tool_call: ToolCall) -> Optional[ToolResult]:
        decision = manager.check(tool_call.name, tool_call.input)
        if decision.behavior is DecisionBehavior.DENY:
            return ToolResult(
                content=f"Permission denied: {decision.reason}",
                is_error=True,
            )
        return None

    return hook

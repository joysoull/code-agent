from my_agent.core.messages import ToolCall
from my_agent.core.permissions import (
    AutoApprover,
    DecisionBehavior,
    PermissionManager,
    PermissionPolicy,
    permission_hook,
)


def test_policy_denies_hard_blocked_bash_command(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("bash", {"command": "sudo reboot"})

    assert decision.behavior is DecisionBehavior.DENY
    assert "deny list" in decision.reason.lower()


def test_policy_denies_windows_system_destructive_command_case_insensitively(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("bash", {"command": "FORMAT C: /FS:NTFS"})

    assert decision.behavior is DecisionBehavior.DENY
    assert "deny list" in decision.reason.lower()


def test_policy_asks_for_destructive_bash_command(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.ASK
    assert "destructive" in decision.reason.lower()


def test_policy_asks_for_windows_destructive_commands(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    commands = [
        "Remove-Item temp -Recurse -Force",
        "rmdir /s build",
        "del temp.txt",
    ]

    for command in commands:
        decision = policy.check("bash", {"command": command})
        assert decision.behavior is DecisionBehavior.ASK
        assert "destructive" in decision.reason.lower()


def test_policy_asks_for_write_outside_workspace(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    decision = policy.check("write_file", {"path": "../outside.txt", "content": "x"})

    assert decision.behavior is DecisionBehavior.ASK
    assert "outside workspace" in decision.reason.lower()


def test_policy_allows_regular_read_and_safe_write(tmp_path):
    policy = PermissionPolicy(workspace_root=tmp_path)

    assert policy.check("read_file", {"path": "README.md"}).behavior is DecisionBehavior.ALLOW
    assert policy.check(
        "write_file",
        {"path": "notes.txt", "content": "x"},
    ).behavior is DecisionBehavior.ALLOW


def test_permission_manager_denies_without_calling_approver(tmp_path):
    class ExplodingApprover:
        def approve(self, tool_name, args, reason):
            raise AssertionError("approver should not be called")

    manager = PermissionManager(PermissionPolicy(tmp_path), ExplodingApprover())

    decision = manager.check("bash", {"command": "sudo reboot"})

    assert decision.behavior is DecisionBehavior.DENY


def test_permission_manager_turns_rejected_ask_into_deny(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(allow=False))

    decision = manager.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.DENY
    assert "rejected" in decision.reason.lower()


def test_permission_manager_turns_accepted_ask_into_allow(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(allow=True))

    decision = manager.check("bash", {"command": "rm temp.txt"})

    assert decision.behavior is DecisionBehavior.ALLOW


def test_permission_hook_returns_tool_result_when_denied(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    hook = permission_hook(manager)

    result = hook(ToolCall(id="toolu_1", name="bash", input={"command": "FORMAT C:"}))

    assert result is not None
    assert result.is_error is True
    assert "permission denied" in result.content.lower()


def test_permission_hook_allows_safe_tool_call(tmp_path):
    manager = PermissionManager(PermissionPolicy(tmp_path), AutoApprover(True))
    hook = permission_hook(manager)

    result = hook(ToolCall(id="toolu_1", name="read_file", input={"path": "README.md"}))

    assert result is None

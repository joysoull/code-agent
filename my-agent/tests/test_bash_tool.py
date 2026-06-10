from my_agent.tools.bash import BashTool


def test_bash_tool_returns_command_output(tmp_path):
    tool = BashTool(cwd=tmp_path)

    result = tool.run({"command": "python -c \"print('hello')\""})

    assert result.is_error is False
    assert result.content.strip() == "hello"

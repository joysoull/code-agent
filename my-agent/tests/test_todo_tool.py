from my_agent.tools.todo import TodoWriteTool


def test_todo_write_updates_in_memory_todos():
    tool = TodoWriteTool()

    result = tool.run({
        "todos": [
            {"content": "Plan change", "status": "completed"},
            {"content": "Edit files", "status": "in_progress"},
        ]
    })

    assert result.is_error is False
    assert result.content == "Updated 2 tasks"
    assert tool.current_todos() == [
        {"content": "Plan change", "status": "completed"},
        {"content": "Edit files", "status": "in_progress"},
    ]


def test_todo_write_rejects_invalid_status():
    tool = TodoWriteTool()

    result = tool.run({"todos": [{"content": "Bad", "status": "started"}]})

    assert result.is_error is True
    assert "invalid status" in result.content.lower()


def test_todo_write_rejects_missing_content():
    tool = TodoWriteTool()

    result = tool.run({"todos": [{"status": "pending"}]})

    assert result.is_error is True
    assert "missing" in result.content.lower()

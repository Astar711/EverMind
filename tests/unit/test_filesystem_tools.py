"""tools.builtin.filesystem 的单元测试：只读工具行为、路径安全与工厂校验。"""

from __future__ import annotations

from pathlib import Path

import pytest

from evermind.core.types import ToolCall, ToolMessage
from evermind.tools import ToolExecutor, ToolRegistry
from evermind.tools.builtin import create_filesystem_tools


def _executor(root: Path, **limits: int) -> ToolExecutor:
    return ToolExecutor(ToolRegistry(create_filesystem_tools(root, **limits)), timeout_seconds=1.0)


async def _call(
    executor: ToolExecutor,
    name: str,
    arguments: dict[str, object],
    *,
    call_id: str = "call_1",
) -> ToolMessage:
    message = await executor.execute(ToolCall(id=call_id, name=name, arguments=arguments))
    assert message.tool_call_id == call_id
    return message


def _try_symlink(link: Path, target: Path) -> bool:
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        return False
    return True


def test_create_returns_expected_tools_and_specs(tmp_path: Path) -> None:
    tools = create_filesystem_tools(tmp_path)

    assert [tool.name for tool in tools] == ["read_file", "list_directory"]

    specs = ToolRegistry(tools).export_specs()
    assert specs[0].parameters["required"] == ["path"]
    assert specs[0].parameters["additionalProperties"] is False
    assert specs[1].parameters["properties"]["path"]["default"] == "."


def test_create_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        create_filesystem_tools(tmp_path / "missing")


def test_create_rejects_file_root(tmp_path: Path) -> None:
    file_path = tmp_path / "a.txt"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError):
        create_filesystem_tools(file_path)


@pytest.mark.parametrize(
    "limits",
    [
        {"max_read_bytes": 0},
        {"max_read_bytes": -1},
        {"max_read_bytes": True},
        {"max_directory_entries": 0},
        {"max_directory_entries": -1},
        {"max_directory_entries": True},
    ],
)
def test_create_rejects_invalid_limits(tmp_path: Path, limits: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        create_filesystem_tools(tmp_path, **limits)


async def test_read_file_returns_file_content(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("你好，EverMind", encoding="utf-8")
    executor = _executor(tmp_path)

    message = await _call(executor, "read_file", {"path": "notes/a.md"}, call_id="call_read")

    assert message == ToolMessage(tool_call_id="call_read", content="你好，EverMind")


async def test_read_file_truncates_and_marks_content(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 50, encoding="utf-8")
    executor = _executor(tmp_path, max_read_bytes=10)

    message = await _call(executor, "read_file", {"path": "big.txt"})

    assert message.content.startswith("x" * 10 + "\n\n[已截断")
    assert "10 字节" in message.content


async def test_read_file_truncation_does_not_break_multibyte_character(tmp_path: Path) -> None:
    (tmp_path / "cn.txt").write_text("你好", encoding="utf-8")
    executor = _executor(tmp_path, max_read_bytes=4)

    message = await _call(executor, "read_file", {"path": "cn.txt"})

    assert message.content.startswith("你\n\n[已截断")


async def test_read_file_rejects_non_utf8_file(tmp_path: Path) -> None:
    (tmp_path / "binary.bin").write_bytes(b"\xff\xfe\x00\x01")
    executor = _executor(tmp_path)

    message = await _call(executor, "read_file", {"path": "binary.bin"})

    assert "不是有效的 UTF-8" in message.content


async def test_read_file_rejects_unsafe_and_invalid_paths(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "notes").mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    executor = _executor(root)

    cases = [
        ("../outside.txt", "超出授权根目录"),
        (str(outside), "不允许使用绝对路径"),
        ("notes", "不是普通文件"),
        ("missing.txt", "路径不存在"),
        ("bad\x00name", "路径包含非法字符"),
        ("", "参数无效"),
    ]
    for relative_path, expected in cases:
        message = await _call(executor, "read_file", {"path": relative_path})
        assert expected in message.content, (relative_path, message.content)


async def test_read_file_rejects_sensitive_files(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("token=1", encoding="utf-8")
    sensitive_paths = [".env", ".env.local", "private.pem", "server.key", "id_rsa", ".git/config"]
    for relative_path in sensitive_paths:
        file_path = tmp_path / relative_path
        if not file_path.exists():
            file_path.write_text("secret", encoding="utf-8")
    executor = _executor(tmp_path)

    for relative_path in sensitive_paths:
        message = await _call(executor, "read_file", {"path": relative_path})
        assert "不允许访问敏感文件或目录" in message.content, relative_path


async def test_symlink_escape_is_rejected_and_internal_symlink_allowed(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    real = root / "real.md"
    real.write_text("inside", encoding="utf-8")
    if not _try_symlink(root / "escape.txt", outside):
        pytest.skip("当前环境不支持创建符号链接")
    assert _try_symlink(root / "alias.md", real)
    executor = _executor(root)

    escaped = await _call(executor, "read_file", {"path": "escape.txt"})
    assert "超出授权根目录" in escaped.content

    allowed = await _call(executor, "read_file", {"path": "alias.md"})
    assert allowed.content == "inside"

    listing = await _call(executor, "list_directory", {})
    assert "escape.txt (symlink)" in listing.content
    assert "alias.md (symlink)" in listing.content


async def test_list_directory_lists_direct_children(tmp_path: Path) -> None:
    (tmp_path / "notes").mkdir()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "notes" / "nested.md").write_text("nested", encoding="utf-8")
    executor = _executor(tmp_path)

    message = await _call(executor, "list_directory", {})

    assert "a.txt (5 bytes)" in message.content
    assert "notes/" in message.content
    assert "nested.md" not in message.content
    assert message.content.index("a.txt") < message.content.index("notes/")

    sub = await _call(executor, "list_directory", {"path": "notes"})
    assert "nested.md (6 bytes)" in sub.content


async def test_list_directory_hides_sensitive_entries(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "private.pem").write_text("KEY", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / "visible.txt").write_text("ok", encoding="utf-8")
    executor = _executor(tmp_path)

    message = await _call(executor, "list_directory", {})

    assert "visible.txt (2 bytes)" in message.content
    assert ".env" not in message.content
    assert "private.pem" not in message.content
    assert ".git" not in message.content
    assert "已忽略敏感条目" in message.content


async def test_list_directory_truncates_entries(tmp_path: Path) -> None:
    for index in range(5):
        (tmp_path / f"file_{index}.txt").write_text(str(index), encoding="utf-8")
    executor = _executor(tmp_path, max_directory_entries=2)

    message = await _call(executor, "list_directory", {})

    assert "已截断：仅显示前 2 项" in message.content
    file_lines = [line for line in message.content.splitlines() if line.endswith("bytes)")]
    assert len(file_lines) == 2


async def test_list_directory_empty_and_non_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    executor = _executor(tmp_path)

    empty = await _call(executor, "list_directory", {"path": "empty"})
    assert empty.content == "（空目录）"

    file_path = await _call(executor, "list_directory", {"path": "a.txt"})
    assert "不是目录" in file_path.content


async def test_list_directory_rejects_outside_and_absolute_paths(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    executor = _executor(root)

    traversal = await _call(executor, "list_directory", {"path": "../outside"})
    assert "超出授权根目录" in traversal.content

    absolute = await _call(executor, "list_directory", {"path": str(outside_dir)})
    assert "不允许使用绝对路径" in absolute.content

"""tools.registry 的单元测试：注册、查找、移除、列举与 Schema 导出。"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict

from evermind.core.types import ToolSpec
from evermind.tools import Tool, ToolRegistry


class _PathArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str


async def _echo_path(args: _PathArgs) -> str:
    return args.path


def _make_tool(name: str) -> Tool[_PathArgs]:
    return Tool(
        name=name,
        description=f"{name} 工具",
        args_model=_PathArgs,
        execute=_echo_path,
    )


def test_register_and_get() -> None:
    registry = ToolRegistry()
    tool = _make_tool("read_file")

    registry.register(tool)

    assert registry.get("read_file") is tool
    assert registry.get("missing") is None
    assert "read_file" in registry
    assert "missing" not in registry
    assert len(registry) == 1


def test_constructor_registers_tools_in_order() -> None:
    first = _make_tool("first")
    second = _make_tool("second")

    registry = ToolRegistry([first, second])

    assert registry.list_tools() == [first, second]
    assert [spec.name for spec in registry.export_specs()] == ["first", "second"]


def test_duplicate_registration_raises_and_keeps_original() -> None:
    registry = ToolRegistry()
    original = _make_tool("read_file")
    duplicate = _make_tool("read_file")
    registry.register(original)

    with pytest.raises(ValueError, match="read_file"):
        registry.register(duplicate)

    assert registry.get("read_file") is original
    assert len(registry) == 1


def test_constructor_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError, match="read_file"):
        ToolRegistry([_make_tool("read_file"), _make_tool("read_file")])


def test_register_rejects_non_tool_object() -> None:
    registry = ToolRegistry()

    with pytest.raises(TypeError):
        registry.register("not-a-tool")  # type: ignore[arg-type]

    assert len(registry) == 0


def test_unregister_removes_and_returns_tool() -> None:
    registry = ToolRegistry()
    tool = _make_tool("read_file")
    registry.register(tool)

    removed = registry.unregister("read_file")

    assert removed is tool
    assert registry.get("read_file") is None
    assert "read_file" not in registry
    assert len(registry) == 0


def test_unregister_unknown_raises_key_error() -> None:
    registry = ToolRegistry()

    with pytest.raises(KeyError) as exc_info:
        registry.unregister("missing")

    assert "missing" in str(exc_info.value)


def test_unregistered_name_can_be_registered_again() -> None:
    registry = ToolRegistry()
    registry.register(_make_tool("read_file"))
    registry.unregister("read_file")
    replacement = _make_tool("read_file")

    registry.register(replacement)

    assert registry.get("read_file") is replacement


def test_list_tools_returns_isolated_copy() -> None:
    registry = ToolRegistry([_make_tool("read_file")])

    tools = registry.list_tools()
    tools.clear()

    assert len(registry) == 1
    assert [tool.name for tool in registry.list_tools()] == ["read_file"]


def test_export_specs_matches_each_tool_to_spec() -> None:
    first = _make_tool("first")
    second = _make_tool("second")
    registry = ToolRegistry([first, second])

    specs = registry.export_specs()

    assert all(isinstance(spec, ToolSpec) for spec in specs)
    assert specs == [first.to_spec(), second.to_spec()]


def test_iteration_yields_registered_tools_in_order() -> None:
    first = _make_tool("first")
    second = _make_tool("second")
    registry = ToolRegistry([first, second])

    assert list(registry) == [first, second]


def test_contains_ignores_non_string_names() -> None:
    registry = ToolRegistry([_make_tool("read_file")])

    assert 123 not in registry
    assert "" not in registry

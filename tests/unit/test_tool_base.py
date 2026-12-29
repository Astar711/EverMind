"""tools.base 的单元测试：Tool 契约、Schema、参数校验与结果归一。"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evermind.core.types import ToolSpec
from evermind.tools.base import Tool, ToolResult, normalize_result


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="相对授权根目录的文件路径")
    max_bytes: int = Field(default=1024, ge=1, le=1_000_000, description="最多读取的字节数")


async def _echo_path(args: ReadFileArgs) -> str:
    return f"read {args.path}"


def _make_tool(execute=_echo_path) -> Tool[ReadFileArgs]:
    return Tool(
        name="read_file",
        description="读取授权目录内的文本文件",
        args_model=ReadFileArgs,
        execute=execute,
    )


def test_to_spec_matches_args_model() -> None:
    spec = _make_tool().to_spec()

    assert isinstance(spec, ToolSpec)
    assert spec.name == "read_file"
    assert spec.description == "读取授权目录内的文本文件"

    schema = spec.parameters
    assert schema["type"] == "object"
    assert set(schema["properties"]) == set(ReadFileArgs.model_fields)
    assert schema["required"] == ["path"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["path"]["type"] == "string"
    assert schema["properties"]["path"]["description"] == "相对授权根目录的文件路径"
    assert schema["properties"]["max_bytes"]["type"] == "integer"
    assert schema["properties"]["max_bytes"]["default"] == 1024
    assert schema["properties"]["max_bytes"]["minimum"] == 1
    assert schema["properties"]["max_bytes"]["maximum"] == 1_000_000


def test_parse_arguments_returns_validated_model() -> None:
    args = _make_tool().parse_arguments({"path": "notes/a.md"})

    assert args == ReadFileArgs(path="notes/a.md", max_bytes=1024)


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"path": "notes/a.md", "max_bytes": "abc"},
        {"path": "notes/a.md", "max_bytes": 0},
        {"path": "notes/a.md", "max_bytes": 1_000_001},
        {"path": 123},
        {"path": "notes/a.md", "unexpected": True},
    ],
)
def test_parse_arguments_rejects_invalid_values(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _make_tool().parse_arguments(arguments)


def test_invalid_arguments_never_reach_execute() -> None:
    calls: list[ReadFileArgs] = []

    async def tracking_execute(args: ReadFileArgs) -> str:
        calls.append(args)
        return "ok"

    tool = _make_tool(tracking_execute)

    with pytest.raises(ValidationError):
        tool.parse_arguments({"path": "notes/a.md", "unexpected": True})

    assert calls == []


async def test_execute_runs_async_handler() -> None:
    tool = _make_tool()
    args = tool.parse_arguments({"path": "notes/a.md"})

    result = await tool.execute(args)

    assert normalize_result(result) == ToolResult(content="read notes/a.md")


def test_tool_is_immutable_and_slotted() -> None:
    tool = _make_tool()

    assert not hasattr(tool, "__dict__")

    with pytest.raises(FrozenInstanceError):
        tool.name = "changed"  # type: ignore[misc]

    with pytest.raises((AttributeError, TypeError)):
        tool.unexpected = "value"  # type: ignore[attr-defined]


@pytest.mark.parametrize("name", ["", "1read", "read file", "read.file", "a" * 65])
def test_invalid_tool_name_rejected(name: str) -> None:
    with pytest.raises(ValueError):
        Tool(
            name=name,
            description="读取文件",
            args_model=ReadFileArgs,
            execute=_echo_path,
        )


@pytest.mark.parametrize("name", ["read_file", "_read", "read-file", "a" * 64])
def test_valid_tool_name_accepted(name: str) -> None:
    tool = Tool(
        name=name,
        description="读取文件",
        args_model=ReadFileArgs,
        execute=_echo_path,
    )

    assert tool.name == name


@pytest.mark.parametrize("description", ["", "   "])
def test_blank_description_rejected(description: str) -> None:
    with pytest.raises(ValueError):
        Tool(
            name="read_file",
            description=description,
            args_model=ReadFileArgs,
            execute=_echo_path,
        )


class _NoForbidArgs(BaseModel):
    path: str


@pytest.mark.parametrize(
    "kwargs",
    [
        {"args_model": dict},
        {"args_model": ReadFileArgs(path="a.md")},
        {"args_model": _NoForbidArgs},
        {"execute": "not-callable"},
    ],
)
def test_invalid_tool_fields_rejected(kwargs: dict[str, object]) -> None:
    defaults: dict[str, object] = {
        "name": "read_file",
        "description": "读取文件",
        "args_model": ReadFileArgs,
        "execute": _echo_path,
    }
    defaults.update(kwargs)

    with pytest.raises((TypeError, ValueError)):
        Tool(**defaults)  # type: ignore[arg-type]


def test_normalize_result_accepts_tool_result_and_text() -> None:
    result = ToolResult(content="失败", is_error=True)

    assert normalize_result(result) is result
    assert normalize_result("文本") == ToolResult(content="文本")
    assert normalize_result("") == ToolResult(content="")


def test_normalize_result_serializes_json_values() -> None:
    assert normalize_result({"msg": "你好"}) == ToolResult(content='{"msg": "你好"}')
    assert normalize_result([1, "a"]) == ToolResult(content='[1, "a"]')
    assert normalize_result(42) == ToolResult(content="42")
    assert normalize_result(True) == ToolResult(content="true")
    assert normalize_result(None) == ToolResult(content="null")


def test_normalize_result_rejects_non_serializable_value() -> None:
    with pytest.raises(TypeError):
        normalize_result(object())


def test_tool_result_validates_field_types() -> None:
    with pytest.raises(TypeError):
        ToolResult(content=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        ToolResult(content="ok", is_error="yes")  # type: ignore[arg-type]

"""tools.executor 的单元测试：成功、失败、超时、取消与异常边界。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

import pytest
from pydantic import BaseModel, ConfigDict

from evermind.core.types import ToolCall, ToolMessage
from evermind.tools import Tool, ToolError, ToolExecutor, ToolRegistry, ToolResult


class _EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    times: int = 1


def _tool(
    name: str,
    handler: Callable[[_EchoArgs], Awaitable[object]],
) -> Tool[_EchoArgs]:
    return Tool(
        name=name,
        description=f"{name} 工具",
        args_model=_EchoArgs,
        execute=handler,
    )


def _executor(*tools: Tool, timeout_seconds: float = 1.0) -> ToolExecutor:
    return ToolExecutor(ToolRegistry(tools), timeout_seconds=timeout_seconds)


async def test_execute_success_preserves_call_id_and_passes_validated_args() -> None:
    received: list[_EchoArgs] = []

    async def echo(args: _EchoArgs) -> str:
        received.append(args)
        return args.text * args.times

    executor = _executor(_tool("echo", echo))
    call = ToolCall(id="call_1", name="echo", arguments={"text": "hi", "times": 2})

    message = await executor.execute(call)

    assert message == ToolMessage(tool_call_id="call_1", content="hihi")
    assert received == [_EchoArgs(text="hi", times=2)]


async def test_execute_serializes_json_result() -> None:
    async def json_tool(args: _EchoArgs) -> object:
        return {"echo": args.text}

    executor = _executor(_tool("json_tool", json_tool))
    call = ToolCall(id="call_json", name="json_tool", arguments={"text": "你好"})

    message = await executor.execute(call)

    assert message.tool_call_id == "call_json"
    assert message.content == '{"echo": "你好"}'


async def test_execute_passes_through_error_tool_result() -> None:
    async def fail(args: _EchoArgs) -> ToolResult:
        return ToolResult(content="业务失败", is_error=True)

    executor = _executor(_tool("fail", fail))

    message = await executor.execute(
        ToolCall(id="call_err_result", name="fail", arguments={"text": "x"})
    )

    assert message.tool_call_id == "call_err_result"
    assert message.content == "业务失败"
    assert message.error_kind == "tool_error"


async def test_execute_unknown_tool_returns_failure_message() -> None:
    called = False

    async def echo(args: _EchoArgs) -> str:
        nonlocal called
        called = True
        return args.text

    executor = _executor(_tool("echo", echo))

    message = await executor.execute(ToolCall(id="call_missing", name="missing", arguments={}))

    assert message.tool_call_id == "call_missing"
    assert message.error_kind == "unknown_tool"
    assert "未知工具" in message.content
    assert "missing" in message.content
    assert called is False


async def test_execute_invalid_arguments_does_not_run_tool_or_echo_values() -> None:
    received: list[_EchoArgs] = []

    async def echo(args: _EchoArgs) -> str:
        received.append(args)
        return args.text

    executor = _executor(_tool("echo", echo))
    secret = "TOP-SECRET-VALUE"
    call = ToolCall(
        id="call_invalid",
        name="echo",
        arguments={"text": secret, "times": "not-int"},
    )

    message = await executor.execute(call)

    assert message.tool_call_id == "call_invalid"
    assert message.error_kind == "invalid_arguments"
    assert "参数无效" in message.content
    assert "times" in message.content
    assert secret not in message.content
    assert received == []


async def test_execute_missing_required_argument_returns_failure_message() -> None:
    async def echo(args: _EchoArgs) -> str:
        return args.text

    executor = _executor(_tool("echo", echo))

    message = await executor.execute(ToolCall(id="call_no_text", name="echo", arguments={}))

    assert message.tool_call_id == "call_no_text"
    assert "参数无效" in message.content
    assert "text" in message.content


async def test_execute_tool_error_returns_failure_message() -> None:
    async def fail(args: _EchoArgs) -> str:
        raise ToolError("文件不存在")

    executor = _executor(_tool("fail", fail))

    message = await executor.execute(
        ToolCall(id="call_tool_error", name="fail", arguments={"text": "x"})
    )

    assert message.tool_call_id == "call_tool_error"
    assert message.content == "工具执行失败：文件不存在"


async def test_execute_empty_tool_error_uses_default_failure_message() -> None:
    async def fail(args: _EchoArgs) -> str:
        raise ToolError()

    executor = _executor(_tool("fail", fail))

    message = await executor.execute(
        ToolCall(id="call_empty_error", name="fail", arguments={"text": "x"})
    )

    assert message.content == "工具执行失败"


async def test_execute_timeout_returns_failure_message() -> None:
    async def block(args: _EchoArgs) -> str:
        await asyncio.Event().wait()
        return "never"

    executor = _executor(_tool("block", block), timeout_seconds=0.01)

    message = await executor.execute(
        ToolCall(id="call_timeout", name="block", arguments={"text": "x"})
    )

    assert message.tool_call_id == "call_timeout"
    assert message.error_kind == "timeout"
    assert "超时" in message.content
    assert "block" in message.content


async def test_execute_per_call_timeout_override() -> None:
    async def block(args: _EchoArgs) -> str:
        await asyncio.Event().wait()
        return "never"

    executor = _executor(_tool("block", block), timeout_seconds=5.0)

    message = await executor.execute(
        ToolCall(id="call_override", name="block", arguments={"text": "x"}),
        timeout_seconds=0.01,
    )

    assert message.tool_call_id == "call_override"
    assert "超时" in message.content


async def test_tool_return_after_cancellation_is_still_a_timeout() -> None:
    async def late(args: _EchoArgs) -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return "late"

    executor = _executor(_tool("late", late), timeout_seconds=0.02)
    message = await executor.execute(ToolCall(id="x", name="late", arguments={"text": "x"}))
    assert message.error_kind == "timeout"


async def test_execute_cancellation_propagates() -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def block(args: _EchoArgs) -> str:
        started.set()
        await release.wait()
        return "done"

    executor = _executor(_tool("block", block), timeout_seconds=5.0)
    task = asyncio.create_task(
        executor.execute(ToolCall(id="call_cancel", name="block", arguments={"text": "x"}))
    )
    await started.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_execute_internal_error_propagates() -> None:
    async def broken(args: _EchoArgs) -> str:
        raise RuntimeError("boom")

    executor = _executor(_tool("broken", broken))

    with pytest.raises(RuntimeError, match="boom"):
        await executor.execute(ToolCall(id="call_broken", name="broken", arguments={"text": "x"}))


async def test_execute_non_serializable_result_propagates() -> None:
    async def bad_return(args: _EchoArgs) -> object:
        return object()

    executor = _executor(_tool("bad_return", bad_return))

    with pytest.raises(TypeError):
        await executor.execute(
            ToolCall(id="call_bad_return", name="bad_return", arguments={"text": "x"})
        )


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_constructor_timeout_rejected(timeout: float) -> None:
    with pytest.raises(ValueError):
        ToolExecutor(ToolRegistry(), timeout_seconds=timeout)


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
async def test_invalid_call_timeout_rejected(timeout: float) -> None:
    executor = ToolExecutor(ToolRegistry())

    with pytest.raises(ValueError):
        await executor.execute(
            ToolCall(id="call_bad_timeout", name="missing", arguments={}),
            timeout_seconds=timeout,
        )

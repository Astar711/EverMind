"""单次工具调用的统一执行边界：查找、校验、超时、错误处理与结果封装。

不负责批量调度、自动重试、模型调用、会话管理或持久化。
"""

from __future__ import annotations

import asyncio
import math
from time import monotonic

from pydantic import ValidationError

from evermind.core.types import ToolCall, ToolMessage
from evermind.tools.base import ToolError, normalize_result
from evermind.tools.registry import ToolRegistry

__all__ = ["DEFAULT_TIMEOUT_SECONDS", "ToolExecutor"]

DEFAULT_TIMEOUT_SECONDS = 30.0


class ToolExecutor:
    """执行单个 `ToolCall`，并始终返回一个保留原始 `tool_call_id` 的 `ToolMessage`。"""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        _validate_timeout(timeout_seconds)
        self._registry = registry
        self._timeout_seconds = timeout_seconds

    async def execute(
        self,
        call: ToolCall,
        *,
        timeout_seconds: float | None = None,
    ) -> ToolMessage:
        """执行一次工具调用。

        可预期的失败（未知工具、参数非法、ToolError、超时）转成内容可读的失败 ToolMessage；
        取消与内部异常原样向上传播，不做自动重试。
        """
        effective_timeout = self._timeout_seconds if timeout_seconds is None else timeout_seconds
        _validate_timeout(effective_timeout)

        tool = self._registry.get(call.name)
        if tool is None:
            return _failure_message(call, "unknown_tool", f"工具调用失败：未知工具 {call.name}")

        try:
            arguments = tool.parse_arguments(call.arguments)
        except ValidationError as exc:
            detail = _format_validation_error(exc)
            return _failure_message(
                call, "invalid_arguments", f"工具调用失败：参数无效（{detail}）"
            )

        try:
            deadline = monotonic() + effective_timeout
            # 工具可能捕获取消并正常返回。即使粗粒度时钟还未越过截止点，
            # 已触发的计时器也不可被这样的迟到结果覆盖。
            task = asyncio.current_task()
            pending = task.cancelling() if task else 0
            async with asyncio.timeout(effective_timeout) as timer:
                raw_result = await tool.execute(arguments)
            if task and task.cancelling() > pending:
                raise asyncio.CancelledError
            if timer.expired() or monotonic() >= deadline:
                raise TimeoutError
        except ToolError as exc:
            message = str(exc).strip()
            content = f"工具执行失败：{message}" if message else "工具执行失败"
            return _failure_message(call, "tool_error", content)
        except TimeoutError:
            return _failure_message(
                call,
                "timeout",
                f"工具执行失败：{call.name} 执行超时（{effective_timeout:g} 秒）",
            )

        result = normalize_result(raw_result)
        return ToolMessage(
            tool_call_id=call.id,
            content=result.content,
            error_kind="tool_error" if result.is_error else None,
        )


def _failure_message(call: ToolCall, kind: str, content: str) -> ToolMessage:
    return ToolMessage(tool_call_id=call.id, content=content, error_kind=kind)


def _validate_timeout(timeout_seconds: float) -> None:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds 必须是大于 0 的有限数字")


def _format_validation_error(exc: ValidationError) -> str:
    """只输出字段位置与错误说明，不回显模型传入的原始参数值。"""
    parts: list[str] = []
    for error in exc.errors(include_url=False, include_input=False, include_context=False):
        location = ".".join(str(item) for item in error["loc"]) or "arguments"
        parts.append(f"{location}: {error['msg']}")
    return "；".join(parts) or "参数不符合 Schema"

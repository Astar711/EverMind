"""Agent 与模型层共享的核心类型、协议与异常。

本模块不依赖任何具体的模型 Provider SDK；`models/` 实现这里的 `ModelClient` 协议。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    """模型请求执行一次工具调用（参数已解析为 JSON 对象）。"""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """向模型声明一个可用工具，`parameters` 为 JSON Schema。"""

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class SystemMessage(BaseModel):
    role: Literal["system"] = "system"
    content: str


class UserMessage(BaseModel):
    role: Literal["user"] = "user"
    content: str


class AssistantMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


class ToolMessage(BaseModel):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str
    # 进程内的结构化结果，模型适配器只发送原协议字段。
    error_kind: (
        Literal["unknown_tool", "invalid_arguments", "tool_error", "timeout", "denied", "blocked"]
        | None
    ) = None


Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


class Usage(BaseModel):
    """模型返回的 token 用量；Provider 未提供的字段保持 None。"""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cache_hit_tokens: int | None = None
    cache_miss_tokens: int | None = None
    reasoning_tokens: int | None = None

    def plus(self, other: Usage) -> Usage:
        """任一轮缺少某个读数，该字段的累计值也只能标为未知。"""
        values = {}
        for key in Usage.model_fields:
            a, b = getattr(self, key), getattr(other, key)
            values[key] = None if a is None or b is None else a + b
        return Usage(**values)


class ModelResponse(BaseModel):
    """一次模型调用的完整结果。"""

    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None


class TextDelta(BaseModel):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ToolCallDelta(BaseModel):
    """流式工具调用分片；调用方应只累积，不在分片阶段解析 JSON。"""

    type: Literal["tool_call_delta"] = "tool_call_delta"
    index: int
    id: str | None = None
    name: str | None = None
    arguments_delta: str = ""


class StreamCompleted(BaseModel):
    """流式响应结束事件，携带已经组装并校验完成的最终响应。"""

    type: Literal["completed"] = "completed"
    response: ModelResponse


StreamEvent = Annotated[
    TextDelta | ToolCallDelta | StreamCompleted,
    Field(discriminator="type"),
]


class RunStatus(StrEnum):
    """一次 Agent Run 的运行/结束状态。"""

    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMED_OUT = "timed_out"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CANCELLED = "cancelled"


class RunLimits(BaseModel):
    """一次 Agent Run 的最大轮次、超时与预算限制。"""

    model_config = ConfigDict(allow_inf_nan=False)

    max_turns: int = Field(default=10, ge=1)
    model_timeout_seconds: float = Field(default=60.0, gt=0)
    tool_timeout_seconds: float = Field(default=30.0, gt=0)
    run_timeout_seconds: float = Field(default=300.0, gt=0)
    max_total_tokens: int | None = Field(default=None, ge=1)


class RunState(BaseModel):
    """一次 Run 运行中的可变状态；消息历史由 Session 维护。"""

    run_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    status: RunStatus = RunStatus.RUNNING
    turns: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    usage: Usage = Field(default_factory=Usage)
    duration_ms: int | None = Field(default=None, ge=0)
    error: str | None = None


class RunResult(BaseModel):
    """一次 Run 结束后的最终返回结果。"""

    run_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    status: RunStatus
    content: str = ""
    turns: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    usage: Usage = Field(default_factory=Usage)
    duration_ms: int = Field(default=0, ge=0)
    error: str | None = None


@runtime_checkable
class ModelClient(Protocol):
    """统一的异步模型调用接口。"""

    @property
    def destination(self) -> str:
        """真实服务地址。受信离线客户端显式声明 local。"""
        ...

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """返回一次完整响应。"""
        ...

    def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """流式返回文本与工具调用分片，最后以 `StreamCompleted` 结束。"""
        ...


class ModelError(Exception):
    """模型层错误基类；调用方无需依赖具体 Provider SDK 的异常类型。"""


class ModelConfigError(ModelError):
    """模型配置缺失或不合法。"""


class ModelAuthenticationError(ModelError):
    """认证失败。"""


class ModelRateLimitError(ModelError):
    """请求被限流。"""


class ModelTimeoutError(ModelError):
    """请求超时。"""


class ModelConnectionError(ModelError):
    """网络连接失败。"""


class ModelResponseError(ModelError):
    """模型响应结构或工具参数不合法。"""


class ModelAPIError(ModelError):
    """Provider 返回的其他 API 错误。"""

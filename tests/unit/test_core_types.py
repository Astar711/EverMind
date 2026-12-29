"""core.types 的消息联合类型、运行契约与基础校验。"""

import pytest
from pydantic import TypeAdapter, ValidationError

from evermind.core.types import (
    AssistantMessage,
    Message,
    RunLimits,
    RunResult,
    RunState,
    RunStatus,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)

message_adapter = TypeAdapter(Message)


def test_user_message_round_trip() -> None:
    message = message_adapter.validate_python({"role": "user", "content": "你好"})

    assert isinstance(message, UserMessage)
    assert message_adapter.dump_python(message) == {"role": "user", "content": "你好"}


def test_assistant_tool_call_round_trip() -> None:
    message = AssistantMessage(
        tool_calls=[ToolCall(id="call_1", name="lookup", arguments={"query": "EverMind"})]
    )

    dumped = message_adapter.dump_python(message, mode="json")
    restored = message_adapter.validate_python(dumped)

    assert dumped["role"] == "assistant"
    assert dumped["tool_calls"][0]["arguments"] == {"query": "EverMind"}
    assert isinstance(restored, AssistantMessage)
    assert restored.tool_calls[0] == ToolCall(
        id="call_1", name="lookup", arguments={"query": "EverMind"}
    )


def test_tool_message_requires_tool_call_id() -> None:
    with pytest.raises(ValidationError):
        ToolMessage(content="result")  # type: ignore[call-arg]


def test_run_status_values_and_string_serialization() -> None:
    assert [status.value for status in RunStatus] == [
        "running",
        "completed",
        "failed",
        "timed_out",
        "budget_exhausted",
        "cancelled",
    ]
    assert str(RunStatus.TIMED_OUT) == "timed_out"
    assert RunStatus("budget_exhausted") is RunStatus.BUDGET_EXHAUSTED


def test_run_limits_defaults() -> None:
    limits = RunLimits()

    assert limits.max_turns == 10
    assert limits.model_timeout_seconds == 60.0
    assert limits.tool_timeout_seconds == 30.0
    assert limits.run_timeout_seconds == 300.0
    assert limits.max_total_tokens is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_turns": 0},
        {"max_turns": -1},
        {"model_timeout_seconds": 0},
        {"model_timeout_seconds": -1},
        {"model_timeout_seconds": float("inf")},
        {"tool_timeout_seconds": 0},
        {"tool_timeout_seconds": -1},
        {"run_timeout_seconds": 0},
        {"run_timeout_seconds": -1},
        {"run_timeout_seconds": float("inf")},
        {"run_timeout_seconds": float("nan")},
        {"max_total_tokens": 0},
        {"max_total_tokens": -1},
    ],
)
def test_run_limits_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RunLimits(**kwargs)  # type: ignore[arg-type]


def test_run_state_defaults_and_round_trip() -> None:
    state = RunState(run_id="run_1", session_id="session_1")

    assert state.status is RunStatus.RUNNING
    assert state.turns == 0
    assert state.tool_calls == 0
    assert state.usage == Usage()
    assert state.duration_ms is None
    assert state.error is None

    state.turns = 2
    state.tool_calls = 3
    state.status = RunStatus.COMPLETED
    dumped = state.model_dump(mode="json")

    assert dumped["status"] == "completed"
    assert RunState.model_validate(dumped) == state


@pytest.mark.parametrize("field", ["run_id", "session_id"])
def test_run_state_rejects_empty_ids(field: str) -> None:
    kwargs = {"run_id": "run_1", "session_id": "session_1", field: ""}

    with pytest.raises(ValidationError):
        RunState(**kwargs)


@pytest.mark.parametrize("field", ["turns", "tool_calls"])
def test_run_state_rejects_negative_counts(field: str) -> None:
    kwargs = {"run_id": "run_1", "session_id": "session_1", field: -1}

    with pytest.raises(ValidationError):
        RunState(**kwargs)


def test_run_result_round_trip() -> None:
    result = RunResult(
        run_id="run_1",
        session_id="session_1",
        status=RunStatus.COMPLETED,
        content="最终回答",
        turns=2,
        tool_calls=3,
        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
        duration_ms=123,
    )

    restored = RunResult.model_validate_json(result.model_dump_json())

    assert restored == result
    assert restored.status is RunStatus.COMPLETED
    assert restored.usage.total_tokens == 15
    assert restored.error is None


def test_run_result_allows_error_info() -> None:
    result = RunResult(
        run_id="run_1",
        session_id="session_1",
        status=RunStatus.FAILED,
        error="模型认证失败",
    )

    assert result.content == ""
    assert result.duration_ms == 0
    assert result.error == "模型认证失败"


def test_run_result_requires_status() -> None:
    with pytest.raises(ValidationError):
        RunResult(run_id="run_1", session_id="session_1")  # type: ignore[call-arg]

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from evermind.core.events import AgentEvent, EventKind
from evermind.core.types import RunStatus, ToolCall
from evermind.observability import Recorder, summarize
from evermind.tools import ToolExecutor, ToolRegistry
from evermind.tools.base import Tool


def event(seq, kind, rid="run", turn=1, tokens=None, **kw):
    return AgentEvent(
        EventKind(kind),
        rid,
        "secret",
        seq,
        turn,
        RunStatus.COMPLETED if kind == "run_finished" else RunStatus.RUNNING,
        seq,
        total_tokens=tokens,
        **kw,
    )


@pytest.mark.parametrize(
    "counts,totals,expected",
    [
        ([1, 3, 0], [585, 1321, 2334], 26),
        ([1, 3, 1, 2, 0], [585, 1321, 2171, 3138, 4363], 43),
        ([1, 2, 0], [585, 1276, 2211], 23),
    ],
)
def test_trace_fixture(counts, totals, expected):
    rec = Recorder(["read_file"])
    seq = 0
    turn = 0

    def emit(kind, **kw):
        nonlocal seq
        seq += 1
        rec(event(seq, kind, turn=turn, **kw))

    emit("run_started")
    for turn, n in enumerate(counts, 1):
        emit("turn_started")
        emit("model_started")
        emit("model_finished", tokens=totals[turn - 1])
        for i in range(1, n + 1):
            emit("tool_requested", index=i)
            emit("tool_started", index=i)
            failed = expected == 43 and (turn, i) == (2, 2)
            emit(
                "tool_finished",
                index=i,
                tool="read_file",
                outcome="tool_error" if failed else "success",
            )
        emit("turn_finished")
    emit("run_finished", tokens=totals[-1])
    report = summarize(rec.take("run"))
    assert report["complete"] and report["events_seen"] == expected
    assert report["total_tokens"] == totals[-1]
    assert sum(r["tokens"] for r in report["turns"]) == totals[-1]
    assert report["started"] == sum(counts)
    if expected == 43:
        assert report["calls"][2]["outcome"] == "tool_error"
        assert [r["tokens"] for r in report["turns"]] == [585, 736, 850, 967, 1225]


def test_gaps_missing_data_and_redaction():
    rec = Recorder(capacity=3)
    rec(event(1, "run_started"))
    rec(event(1, "run_started", "two"))
    rec(event(2, "tool_finished", tool="secret", outcome="secret"))
    rec(event(2, "tool_finished"))
    rec(event(4, "model_finished"))
    rec(event(5, "run_finished", tokens=33))
    report = summarize(rec.take("run"))
    assert report["missing"] == report["dropped"] == 1 and not report["complete"]
    assert "secret" not in str(report) and report["total_tokens"] == 33
    assert summarize(rec.take("two"))["status"] == "unknown"


async def test_external_cancel_suppressed_in_tool_still_cancels():
    class Args(BaseModel):
        model_config = ConfigDict(extra="forbid")

    started = asyncio.Event()

    async def late(args):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return "late"

    executor = ToolExecutor(ToolRegistry([Tool("late", "dummy", Args, late)]))
    task = asyncio.create_task(executor.execute(ToolCall(id="a", name="late")))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

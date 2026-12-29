"""角色必须先看到一次成功查证，才能提交有依据或证据不足的结论。"""

import asyncio
import sqlite3

import pytest

from evermind.capabilities import roles
from evermind.core.types import ModelResponse, RunLimits, ToolCall


@pytest.mark.parametrize("reviewer", [False, True])
async def test_empty_search_and_tool_errors_remain_distinct(reviewer):
    empty = await roles.run_role("test", "q", lambda _: [], reviewer=reviewer)
    assert empty["status"] == "insufficient" and not empty["refs"]

    def unavailable(_):
        raise sqlite3.OperationalError("sensitive detail")

    failed = await roles.run_role("test", "q", unavailable, reviewer=reviewer)
    assert failed["status"] == "failed" and "sensitive detail" not in str(failed)


async def test_late_result_is_neither_evidence_nor_successful_empty_lookup(monkeypatch):
    monkeypatch.setattr(
        roles,
        "RunLimits",
        lambda **kw: RunLimits(**(kw | {"tool_timeout_seconds": 0.01})),
    )

    async def late(_):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            return ["late"]

    failed = await roles.run_role("test", "q", late)
    assert failed["trace"]["calls"][0]["outcome"] == "timeout"
    assert failed["status"] == "failed" and not failed["refs"]


@pytest.mark.parametrize("mode", ["skip", "same_turn", "wrong_query"])
async def test_empty_proposal_cannot_bypass_search(mode):
    class Premature:
        destination = "local"

        def __init__(self):
            self.turn = 0

        async def complete(self, messages, **kwargs):
            self.turn += 1
            calls = []
            if self.turn == 1 and mode != "skip":
                query = "q" if mode == "same_turn" else "different"
                calls.append(
                    ToolCall(id="check", name="search_sources", arguments={"query": query})
                )
            if self.turn == (2 if mode == "wrong_query" else 1):
                calls.append(
                    ToolCall(
                        id="proposal",
                        name="propose_progress",
                        arguments={"refs": [], "state": "insufficient"},
                    )
                )
            if calls:
                return ModelResponse(tool_calls=calls, finish_reason="tool_calls")
            return ModelResponse(content="done", finish_reason="stop")

    failed = await roles.run_role("test", "q", lambda _: [], model=Premature())
    assert failed["status"] == "failed"
    assert failed["trace"]["blocked"] == 1

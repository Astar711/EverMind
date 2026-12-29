"""Agent 控制流回归，包括畸形响应、干预、取消、超时与预算。"""

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict

from evermind.core import Agent, Session
from evermind.core.context import ContextBuilder
from evermind.core.events import EventKind
from evermind.core.hooks import Stage
from evermind.core.permission import PermissionPolicy
from evermind.core.types import (
    ModelConnectionError,
    ModelResponse,
    ModelTimeoutError,
    RunLimits,
    RunResult,
    RunStatus,
    StreamCompleted,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
)
from evermind.tools import Tool, ToolRegistry


class Stub:
    destination = "local"

    def __init__(self, *items):
        self.items = list(items)
        self.requests = []

    async def complete(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def stream(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            yield item


def answer(text="ok", tokens=5):
    return ModelResponse(content=text, finish_reason="stop", usage=Usage(total_tokens=tokens))


def request(*ids):
    return ModelResponse(
        finish_reason="tool_calls",
        tool_calls=[ToolCall(name="lookup", id=i, arguments={"key": i}) for i in ids],
        usage=Usage(total_tokens=4),
    )


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str


def make_agent(model, *, handler=None, policy=None, **kwargs):
    seen = []

    async def lookup(args):
        seen.append(args.key)
        if handler:
            return await handler(args)
        return "private-value"

    agent = Agent(
        model,
        registry=ToolRegistry([Tool("lookup", "look up key", Args, lookup)]),
        policy=policy or PermissionPolicy(allowed_tools=frozenset({"lookup"})),
        **kwargs,
    )
    return agent, seen


async def test_follow_up_session_isolation_and_result_snapshot():
    model = Stub(answer(), answer("second"), answer("other"))
    agent = Agent(model)
    session = Session()
    first = await agent.run("one", session=session)
    follow = await agent.run("two", session=session)
    other = await agent.run("three")
    assert first.run_id != follow.run_id
    assert first.session_id == follow.session_id != other.session_id
    assert all(r.turns == 1 and r.usage.total_tokens == 5 for r in [first, follow, other])
    assert [m.content for m in model.requests[1][0]] == ["one", "ok", "two"]
    assert [m.content for m in model.requests[2][0]] == ["three"]
    assert len(session.messages) == 4
    assert not agent.cancel(first.run_id)
    assert agent.state(first.run_id) is None


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (ModelResponse(content="partial"), "invalid_response"),
        (ModelResponse(finish_reason="stop"), "invalid_response"),
        (ModelResponse(finish_reason="length", content="cut"), "invalid_response"),
        (ModelResponse(finish_reason="tool_calls"), "invalid_response"),
        (request("same", "same"), "invalid_response"),
        (request(""), "invalid_response"),
        (request("a").model_copy(update={"finish_reason": "stop"}), "invalid_response"),
        (ModelConnectionError("private"), "model_error"),
        (RuntimeError("private"), "internal_error"),
    ],
)
async def test_invalid_response_never_executes_or_commits(reply, reason):
    agent, seen = make_agent(Stub(reply))
    session = Session()
    events = []
    agent.subscribe(events.append)
    result = await agent.run("sensitive", session=session)
    assert result.status == RunStatus.FAILED and result.error == reason
    assert not seen and len(session.messages) == 1
    assert "private" not in repr(result) + repr(events)
    assert "sensitive" not in repr(events)
    assert events[-1].outcome == reason


@pytest.mark.parametrize(
    "tail",
    [
        [],
        [ModelConnectionError("private")],
        [StreamCompleted(response=ModelResponse(content="draft"))],
        [StreamCompleted(response=request("a")), StreamCompleted(response=answer())],
        [StreamCompleted(response=request("a")), TextDelta(text="extra")],
    ],
)
async def test_broken_stream_does_not_execute_or_commit(tail):
    model = Stub(TextDelta(text="draft"), ToolCallDelta(index=0, arguments_delta="{"), *tail)
    agent, seen = make_agent(model)
    session = Session()
    events = []
    agent.subscribe(events.append)
    parts = [part async for part in agent.stream("q", session=session)]
    assert parts[0].text == "draft"
    assert parts[-1].status == RunStatus.FAILED and parts[-1].content == ""
    assert not seen and len(session.messages) == 1
    assert "draft" not in repr(events)


async def test_slow_preview_keeps_terminal_result():
    model = Stub(
        *[TextDelta(text="x") for _ in range(200)], StreamCompleted(response=answer("x" * 200))
    )
    agent = Agent(model)
    parts = [part async for part in agent.stream("q")]
    assert isinstance(parts[-1], RunResult)
    assert parts[-1].content == "x" * 200 and len(parts) <= 65


@pytest.mark.parametrize("where", ["name", "rule", "hook"])
async def test_denied_calls_are_feedback_not_executions(where):
    allowed = frozenset() if where == "name" else frozenset({"lookup"})
    policy = PermissionPolicy(allowed_tools=allowed, tool_rule=lambda _: where != "rule")
    model = Stub(request("a"), answer("unknown"))
    agent, seen = make_agent(model, policy=policy)
    events = []
    agent.subscribe(events.append)
    if where == "hook":
        agent.hooks.add(Stage.BEFORE_TOOL, lambda ctx: False)
    result = await agent.run("q")
    assert result.status == RunStatus.COMPLETED
    assert not seen and result.tool_calls == 0
    assert model.requests[1][0][-1].tool_call_id == "a"
    assert model.requests[1][0][-1].error_kind == ("blocked" if where == "hook" else "denied")
    assert any(e.kind == EventKind.TOOL_BLOCKED for e in events)
    assert all(e.kind != EventKind.TOOL_STARTED for e in events)
    if where == "name":
        assert not model.requests[0][1]["tools"]


async def test_hooks_cannot_replace_arguments_or_export_blocked_content():
    model = Stub(request("original"), answer())
    agent, seen = make_agent(model)

    def mutate(view):
        view.call.arguments["key"] = "changed"
        view.state.turns = 999

    agent.hooks.add(Stage.BEFORE_TOOL, mutate)
    agent.hooks.add(Stage.AFTER_TOOL, lambda _: False)
    result = await agent.run("q")
    assert seen == ["original"]
    assert result.turns == 2
    assert model.requests[-1][0][-1].error_kind == "blocked"
    assert "private-value" not in repr(model.requests)


@pytest.mark.parametrize(
    "stage",
    [
        Stage.BEFORE_RUN,
        Stage.BEFORE_MODEL,
        Stage.AFTER_MODEL,
        Stage.BEFORE_TOOL,
        Stage.AFTER_TOOL,
        Stage.AFTER_RUN,
    ],
)
async def test_hook_failure_fails_closed_except_post_commit_cleanup(stage):
    model = Stub(request("a"), answer())
    agent, seen = make_agent(model)
    agent.hooks.add(stage, lambda _: 1 / 0)
    result = await agent.run("q")
    if stage == Stage.AFTER_RUN:
        assert result.status == RunStatus.COMPLETED and agent.hooks.cleanup_failures == 1
    else:
        assert result.status == RunStatus.FAILED and result.error == "hook_error"
        assert len(model.requests) == (0 if stage in (Stage.BEFORE_RUN, Stage.BEFORE_MODEL) else 1)
        assert len(seen) == (1 if stage == Stage.AFTER_TOOL else 0)


async def test_destination_change_while_checking_denies_first_request():
    model = Stub(answer())
    model.destination = "https://approved.test"
    policy = PermissionPolicy(destination=model.destination, request_rule=lambda _: True)
    agent = Agent(model, policy=policy)
    agent.hooks.add(
        Stage.BEFORE_MODEL, lambda _: setattr(model, "destination", "https://other.test")
    )
    result = await agent.run("private")
    assert result.error == "model_denied" and not model.requests


@pytest.mark.parametrize(
    ("responses", "limit", "reason"),
    [
        ([answer()], 1, "token_budget"),
        ([answer(tokens=None)], 15, "usage_unknown"),
        ([answer(tokens=16)], 15, "token_budget"),
        ([request("a")], 4, "token_budget"),
        ([request("a")], 7, "token_budget"),
        ([request("a"), answer(tokens=6)], 10, None),
    ],
)
async def test_budget_caps_actual_model_request(responses, limit, reason):
    model = Stub(*responses)
    agent, seen = make_agent(
        model, limits=RunLimits(max_total_tokens=limit), context=ContextBuilder(count=len)
    )
    result = await agent.run("q")
    assert result.error == reason
    if limit == 1:
        assert not model.requests
    else:
        assert model.requests[0][1]["max_tokens"] == limit - 2
    if limit == 10:
        assert result.usage.total_tokens == 10
        assert model.requests[1][1]["max_tokens"] == 2
    if limit == 4:
        assert not seen


async def test_last_turn_can_answer_but_cannot_launch_more_tools():
    limits = RunLimits(max_turns=1)
    result = await Agent(Stub(answer()), limits=limits).run("q")
    assert result.status == RunStatus.COMPLETED
    agent, seen = make_agent(Stub(request("a")), limits=limits)
    result = await agent.run("q")
    assert result.status == RunStatus.BUDGET_EXHAUSTED and not seen
    assert result.turns == 1 and result.error == "turn_budget"


async def test_no_room_for_current_prompt():
    model = Stub(answer())
    result = await Agent(model, context=ContextBuilder(max_input_tokens=2)).run("q")
    assert result.error == "context_overflow" and not model.requests


class Waiting:
    destination = "local"

    def __init__(self):
        self.started = asyncio.Event()
        self.closed = asyncio.Event()

    async def complete(self, messages, **kwargs):
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.closed.set()

    async def stream(self, messages, **kwargs):
        yield TextDelta(text="draft")
        await self.complete(messages)


@pytest.mark.parametrize("scope", ["model", "run"])
async def test_timeout_scope(scope):
    model = Waiting()
    limits = RunLimits(**{f"{scope}_timeout_seconds": 0.05})
    result = await Agent(model, limits=limits).run("q")
    assert model.closed.is_set()
    assert result.status == RunStatus.TIMED_OUT and result.error == f"{scope}_timeout"


async def test_sdk_timeout():
    result = await Agent(Stub(ModelTimeoutError("sk-secret"))).run("q")
    assert result.status == RunStatus.TIMED_OUT and result.error == "model_timeout"


async def test_tool_timeout_returns_feedback_and_internal_failure_terminates():
    async def slow(args):
        await asyncio.Event().wait()

    model = Stub(request("a"), answer("fallback"))
    agent, _ = make_agent(model, handler=slow, limits=RunLimits(tool_timeout_seconds=0.03))
    result = await agent.run("q")
    assert result.content == "fallback" and model.requests[1][0][-1].error_kind == "timeout"

    async def broken(args):
        raise RuntimeError("sk-secret")

    agent, _ = make_agent(Stub(request("a")), handler=broken)
    result = await agent.run("q")
    assert result.status == RunStatus.FAILED and "sk-secret" not in repr(result)


async def test_cancel_while_model_waits_and_block_concurrent_session():
    model = Waiting()
    events = []
    session = Session()
    agent = Agent(model)
    agent.subscribe(events.append)
    task = asyncio.create_task(agent.run("private", session=session))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    run_id = session.active_run_id
    snapshot = agent.state(run_id)
    snapshot.turns = 42
    assert agent.state(run_id).turns == 1
    with pytest.raises(RuntimeError):
        await agent.run("other", session=session)
    assert agent.cancel(run_id) and not agent.cancel(run_id)
    result = await asyncio.wait_for(task, timeout=1)
    assert result.status == RunStatus.CANCELLED and result.error == "user_cancelled"
    assert model.closed.is_set()
    assert session.active_run_id is None and not agent.cancel(run_id)
    assert [e.kind for e in events].count(EventKind.RUN_FINISHED) == 1
    assert events[-1].status == result.status
    agent.model = Stub(answer())
    assert (await agent.run("new", session=session)).status == RunStatus.COMPLETED


async def test_cancel_between_two_tools_does_not_publish_partial_group():
    agent, seen = make_agent(Stub(request("a", "b")))
    session = Session()
    agent.hooks.add(Stage.AFTER_TOOL, lambda ctx: agent.cancel(ctx.state.run_id))
    result = await agent.run("q", session=session)
    assert result.status == RunStatus.CANCELLED and seen == ["a"]
    assert len(session.messages) == 1 and result.tool_calls == 1


async def test_external_task_cancellation_propagates():
    model = Waiting()
    agent = Agent(model)
    events = []
    agent.subscribe(events.append)
    session = Session()
    task = asyncio.create_task(agent.run("q", session=session))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session.active_run_id is None and model.closed.is_set()
    assert events[-1].status == RunStatus.CANCELLED and events[-1].outcome == "task_cancelled"


async def test_stream_close_releases_session_and_waiting_model():
    model = Waiting()
    session = Session()
    agent = Agent(model)
    stream = agent.stream("q", session=session)
    first = await anext(stream)
    assert first.text == "draft"
    await stream.aclose()
    assert model.closed.is_set() and session.active_run_id is None
    assert len(session.messages) == 1


async def test_timeout_cannot_be_turned_into_success_by_late_model():
    class LateModel:
        destination = "local"

        async def complete(self, messages, **kwargs):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return answer("late")

    agent = Agent(LateModel(), limits=RunLimits(model_timeout_seconds=0.03))
    result = await agent.run("q")
    assert result.status == RunStatus.TIMED_OUT and not result.content


async def test_malformed_response_keeps_metered_usage():
    model = Stub(answer(tokens=17).model_copy(update={"finish_reason": "length"}))
    result = await Agent(model).run("q")
    assert result.status == RunStatus.FAILED
    assert result.usage.total_tokens == 17


async def test_subscriber_failure_is_not_a_user_cancel():
    agent = Agent(Stub(answer()))

    def cancelled_observer(event):
        raise asyncio.CancelledError

    agent.subscribe(cancelled_observer)
    result = await agent.run("q")
    assert result.status == RunStatus.COMPLETED
    assert agent.events.failures > 0


async def test_guard_against_endpoint_drift_at_dispatch():
    model = Stub(answer())
    agent = Agent(model)

    def change_endpoint(event):
        if event.kind == EventKind.MODEL_STARTED:
            model.destination = "https://not-approved.test"

    agent.subscribe(change_endpoint)
    result = await agent.run("q")
    assert not model.requests
    assert result.error == "model_denied"


async def test_previously_accepted_cancel_wins_over_cleanup_failure():
    class FailingCleanup(Waiting):
        async def complete(self, messages, **kwargs):
            try:
                await super().complete(messages, **kwargs)
            finally:
                raise ModelConnectionError("connection closed")

    model = FailingCleanup()
    agent = Agent(model)
    events = []
    agent.subscribe(events.append)
    session = Session()
    task = asyncio.create_task(agent.run("q", session=session))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    assert agent.cancel(session.active_run_id)
    result = await asyncio.wait_for(task, timeout=1)
    assert result.status == RunStatus.CANCELLED
    assert events[-1].outcome == "user_cancelled"
    assert sum(e.kind == EventKind.RUN_FINISHED for e in events) == 1


async def test_cancelling_tool_in_progress_stops_next_tool_and_model():
    started = asyncio.Event()

    async def slow(args):
        started.set()
        await asyncio.Event().wait()

    session = Session()
    model = Stub(request("a", "b"), answer())
    agent, seen = make_agent(model, handler=slow)
    task = asyncio.create_task(agent.run("q", session=session))
    await asyncio.wait_for(started.wait(), timeout=1)
    assert agent.cancel(session.active_run_id)
    result = await asyncio.wait_for(task, timeout=1)
    assert result.status == RunStatus.CANCELLED and seen == ["a"]
    assert len(model.requests) == len(session.messages) == 1


async def test_concurrent_sessions_cancel_only_one_run():
    class Selective(Waiting):
        async def complete(self, messages, **kwargs):
            if messages[-1].content == "first":
                return await super().complete(messages, **kwargs)
            return answer(messages[-1].content)

    model = Selective()
    agent = Agent(model)
    a, b = Session(), Session()
    waiting = asyncio.create_task(agent.run("first", session=a))
    await asyncio.wait_for(model.started.wait(), timeout=1)
    second = await agent.run("second", session=b)
    assert not agent.cancel(second.run_id)
    assert agent.cancel(a.active_run_id)
    assert (await waiting).status == RunStatus.CANCELLED
    assert second.status == RunStatus.COMPLETED and second.content == "second"
    assert "first" not in repr(b.messages)


async def test_reject_late_cancel_after_answer_commit():
    agent = Agent(Stub(answer()))
    attempts = []

    def late(event):
        if event.kind == EventKind.RUN_FINISHED:
            attempts.append(agent.cancel(event.run_id))

    agent.subscribe(late)
    result = await agent.run("q")
    assert result.status == RunStatus.COMPLETED and attempts == [False]


@pytest.mark.parametrize("late_answer", [False, True])
async def test_run_timer_expired_before_next_clock_tick(monkeypatch, late_answer):
    """模拟事件循环已触发整次超时、内核读取的粗粒度时钟还未跳变。"""
    monkeypatch.setattr("evermind.core.loop.monotonic", lambda: 10.0)

    class InterruptedModel(Waiting):
        async def complete(self, messages, **kwargs):
            try:
                await super().complete(messages, **kwargs)
            except asyncio.CancelledError:
                if late_answer:
                    return answer("late")
                raise

    model = InterruptedModel()
    agent = Agent(model, limits=RunLimits(run_timeout_seconds=0.03))
    events = []
    agent.subscribe(events.append)
    session = Session()
    result = await agent.run("q", session=session)
    assert model.closed.is_set()
    assert result.status == RunStatus.TIMED_OUT and result.error == "run_timeout"
    assert result.content == "" and len(session.messages) == 1
    assert session.active_run_id is None
    assert [e.outcome for e in events if e.kind == EventKind.RUN_FINISHED] == ["run_timeout"]

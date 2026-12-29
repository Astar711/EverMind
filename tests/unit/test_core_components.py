"""Core 组件测试，覆盖观察、干预、权限及消息窗口边界。"""

import pytest

from evermind.core.context import BudgetExceeded, ContextBuilder, ContextOverflow
from evermind.core.events import AgentEvent, EventBus, EventKind
from evermind.core.hooks import HookContext, HookError, Hooks, Stage
from evermind.core.permission import ModelRequest, PermissionPolicy
from evermind.core.session import Session
from evermind.core.types import (
    AssistantMessage,
    RunState,
    RunStatus,
    ToolCall,
    ToolMessage,
    ToolSpec,
    Usage,
    UserMessage,
)


def test_observers_isolated_and_unsubscribed():
    bus = EventBus()
    event = AgentEvent(EventKind.RUN_STARTED, "r", "s", 1, 0, RunStatus.RUNNING, 0)
    seen = []

    def corrupt(item):
        item.status = RunStatus.FAILED

    bus.subscribe(corrupt)
    unsubscribe = bus.subscribe(seen.append)
    bus.publish(event)
    unsubscribe()
    bus.publish(event)
    assert bus.failures == 2
    assert seen == [event]
    assert seen[0].status == RunStatus.RUNNING


async def test_hook_snapshot_and_veto():
    hooks = Hooks()
    state = RunState(run_id="r", session_id="s")
    ctx = HookContext(Stage.BEFORE_MODEL, state)

    def mutate(view):
        view.state.turns = 123

    async def stop(view):
        assert view.state.turns == 0
        return False

    hooks.add(ctx.stage, mutate)
    hooks.add(ctx.stage, stop)
    hooks.add(ctx.stage, lambda _: pytest.fail("不应继续"))
    assert not await hooks.allow(ctx)
    assert state.turns == 0


async def test_invalid_hook_fails_closed():
    hooks = Hooks()
    hooks.add(Stage.BEFORE_RUN, lambda _: "ask")
    with pytest.raises(HookError):
        await hooks.allow(HookContext(Stage.BEFORE_RUN, RunState(run_id="r", session_id="s")))


def test_only_explicit_grants_allow_requests():
    call = ToolCall(id="c", name="read_file")
    request = ModelRequest("https://example.test", (UserMessage(content="secret"),), (), None)
    assert not PermissionPolicy().allows_tool(call)
    assert not PermissionPolicy(destination=request.destination).allows_model(request)
    policy = PermissionPolicy(
        allowed_tools=frozenset({"read_file"}),
        tool_rule=lambda _: "ask",
        destination=request.destination,
        request_rule=lambda _: 1 / 0,
    )
    assert not policy.allows_tool(call)
    assert not policy.allows_model(request)


def test_session_owner_grouping_and_snapshot():
    session = Session()
    session.begin("r1", "first")
    with pytest.raises(RuntimeError):
        session.begin("r2", "concurrent")
    call = ToolCall(id="c", name="read")
    assistant = AssistantMessage(tool_calls=[call])
    result = ToolMessage(tool_call_id="c", content="hello")
    with pytest.raises(ValueError):
        session.commit("r1", assistant)
    with pytest.raises(ValueError):
        session.commit("r1", assistant, (ToolMessage(tool_call_id="b", content="no"),))
    assert len(session.messages) == 1
    session.commit("r1", assistant, (result,))
    result.content = "tampered"
    session.messages[-1].content = "mutated"
    assert session.messages[-1].content == "hello"
    session.end("r1")
    session.begin("r2", "next")
    with pytest.raises(RuntimeError):
        session.commit("r1", assistant, (result,))


def test_context_drops_whole_old_question_and_counts_tools():
    session = Session()
    session.begin("a", "first")
    session.commit("a", AssistantMessage(content="answer"))
    session.end("a")
    session.begin("b", "next")
    tools = (ToolSpec(name="read"),)
    builder = ContextBuilder(max_input_tokens=4, count=len)
    request = builder.build(session, "system", tools, "local", 8)
    assert [m.content for m in request.messages] == ["system", "next"]
    assert request.max_tokens == 5
    assert len(session.messages) == 3
    with pytest.raises(BudgetExceeded):
        builder.build(session, "system", tools, "local", 3)
    with pytest.raises(ContextOverflow):
        ContextBuilder(2, len).build(session, "system", tools, "local", None)


def test_usage_unknown_stays_unknown():
    left = Usage(input_tokens=0, output_tokens=3, total_tokens=3)
    merged = left.plus(Usage(input_tokens=4))
    assert merged.input_tokens == 4
    assert merged.output_tokens is None and merged.total_tokens is None

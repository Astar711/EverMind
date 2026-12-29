"""基于真实文件与反馈驱动的离线模型验证多轮循环，两种传输共用判定。"""

from uuid import uuid4

import pytest

from evermind.core import Agent, Session
from evermind.core.events import EventKind
from evermind.core.hooks import Hooks, Stage
from evermind.core.permission import PermissionPolicy
from evermind.core.types import (
    ModelResponse,
    RunResult,
    RunStatus,
    StreamCompleted,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    Usage,
    UserMessage,
)
from evermind.tools import ToolRegistry
from evermind.tools.builtin import create_filesystem_tools

ALLOWED = frozenset({"read_file", "list_directory"})


class FeedbackModel:
    """基于最近一次观察决定下一步，只能从收到的消息获得文件名和正文。"""

    destination = "local"

    def __init__(self, stale=False):
        self.stale = stale
        self.requests = []

    def respond(self, messages, tools):
        self.requests.append((messages, tools))
        last = messages[-1]
        calls = []
        answer = ""
        if isinstance(last, UserMessage) and self.stale:
            calls.append(ToolCall(id="old", name="read_file", arguments={"path": "old.txt"}))
        elif isinstance(last, UserMessage) or last.error_kind:
            calls.append(ToolCall(id="ls", name="list_directory"))
        elif last.tool_call_id == "ls":
            for line in last.content.splitlines():
                path = line.split(" (")[0]
                if path.startswith("note-"):
                    calls.append(ToolCall(id=path, name="read_file", arguments={"path": path}))
            if not calls:
                answer = "缺少依据"
        else:
            answer = "|".join(
                m.content
                for m in messages
                if isinstance(m, ToolMessage) and m.tool_call_id.startswith("note-")
            )
        return ModelResponse(
            content=answer,
            tool_calls=calls,
            finish_reason="tool_calls" if calls else "stop",
            usage=Usage(input_tokens=4, output_tokens=3, total_tokens=7),
        )

    async def complete(self, messages, *, tools):
        return self.respond(messages, tools)

    async def stream(self, messages, *, tools):
        response = self.respond(messages, tools)
        for index, call in enumerate(response.tool_calls):
            yield ToolCallDelta(index=index, id=call.id, name=call.name, arguments_delta="{")
        if response.content:
            yield TextDelta(text=response.content)
        yield StreamCompleted(response=response)


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("evidence", [True, False])
async def test_feedback_changes_path_and_both_transports_match(tmp_path, stale, evidence):
    (tmp_path / "other.txt").write_text("irrelevant", encoding="utf-8")
    if evidence:
        for prefix in ("A", "B"):
            (tmp_path / f"note-{prefix}-{uuid4().hex}.txt").write_text(prefix, encoding="utf-8")
    paths = []
    for streaming in (False, True):
        model = FeedbackModel(stale)
        events, stages = [], []
        hooks = Hooks()
        for stage in Stage:
            hooks.add(stage, lambda ctx, current=stages: current.append(ctx.stage))
        agent = Agent(
            model,
            system="根据证据回答",
            registry=ToolRegistry(create_filesystem_tools(tmp_path)),
            policy=PermissionPolicy(allowed_tools=ALLOWED),
            hooks=hooks,
        )
        session = Session()
        agent.subscribe(events.append)
        if streaming:
            parts = [p async for p in agent.stream("查笔记", session=session)]
            result = parts[-1]
            assert isinstance(result, RunResult)
            assert parts[:-1] == [TextDelta(text=result.content)]
        else:
            result = await agent.run("查笔记", session=session)
        assert result.status == RunStatus.COMPLETED
        assert result.content == ("A|B" if evidence else "缺少依据")
        assert result.turns == len(model.requests) == 2 + int(evidence) + int(stale)
        assert result.tool_calls == 1 + 2 * int(evidence) + int(stale)
        assert result.usage.total_tokens == 7 * result.turns
        assert len(session.messages) == 1 + result.turns + result.tool_calls
        assert stages[0] == Stage.BEFORE_RUN and stages[-1] == Stage.AFTER_RUN
        assert stages.count(Stage.AFTER_MODEL) == stages.count(Stage.BEFORE_MODEL) == result.turns
        assert (
            stages.count(Stage.AFTER_TOOL) == stages.count(Stage.BEFORE_TOOL) == result.tool_calls
        )
        assert [e.seq for e in events] == list(range(1, len(events) + 1))
        assert events[-1].status == result.status
        assert sum(e.kind == EventKind.RUN_FINISHED for e in events) == 1
        assert sum(e.outcome == "tool_error" for e in events) == int(stale)
        assert all("note-" not in repr(e) for e in events)
        assert all(m[0].role == "system" for m, _ in model.requests)
        assert all({s.name for s in specs} == ALLOWED for _, specs in model.requests)
        paths.append(
            (
                session.messages,
                model.requests,
                [e.kind for e in events if e.kind != EventKind.TEXT_DELTA],
            )
        )
    assert paths[0] == paths[1]


@pytest.mark.parametrize("streaming", [False, True])
async def test_local_success_does_not_authorize_next_request(tmp_path, streaming):
    (tmp_path / "note-private.txt").write_text("sensitive", encoding="utf-8")
    model = FeedbackModel()
    model.destination = "https://example.test"
    checked = []

    def authorize(request):
        checked.append(request.destination)
        return all("sensitive" not in m.content for m in request.messages)

    session = Session()
    agent = Agent(
        model,
        registry=ToolRegistry(create_filesystem_tools(tmp_path)),
        policy=PermissionPolicy(
            allowed_tools=ALLOWED, destination=model.destination, request_rule=authorize
        ),
    )
    events = []
    agent.subscribe(events.append)
    if streaming:
        result = [v async for v in agent.stream("read", session=session)][-1]
    else:
        result = await agent.run("read", session=session)
    assert result.status == RunStatus.FAILED and result.error == "model_denied"
    assert result.turns == len(model.requests) == 2
    assert checked == [model.destination] * 3
    assert "sensitive" in session.messages[-1].content
    assert "sensitive" not in repr(model.requests) + repr(events) + repr(result)
    follow = await agent.run("follow", session=session)
    assert follow.error == "model_denied" and follow.turns == 0
    assert len(model.requests) == 2


async def test_permissions_do_not_replace_real_filesystem_checks(tmp_path):
    model = FeedbackModel(stale=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "old.txt").write_text("private", encoding="utf-8")
    agent = Agent(
        model,
        registry=ToolRegistry(create_filesystem_tools(outside)),
        policy=PermissionPolicy(allowed_tools=ALLOWED),
    )
    session = Session()
    result = await agent.run("read", session=session)
    assert result.content == "缺少依据"
    assert session.messages[2].error_kind == "tool_error"
    assert "private" not in repr(session.messages)

"""DeepSeek 适配器的离线单元测试（不访问网络）。"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import (
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage

from evermind.core.types import (
    AssistantMessage,
    ModelAuthenticationError,
    ModelRateLimitError,
    ModelResponseError,
    ModelTimeoutError,
    StreamCompleted,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from evermind.models.deepseek import DeepSeekConfig, DeepSeekModel


class _StubCompletions:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.last_kwargs: dict[str, Any] | None = None

    async def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self.result


class _StubClient:
    def __init__(self, result: Any) -> None:
        self.completions = _StubCompletions(result)
        self.chat = SimpleNamespace(completions=self.completions)


async def _aiter(items: list[Any]) -> AsyncIterator[Any]:
    for item in items:
        yield item


def _make_model(client: Any) -> DeepSeekModel:
    return DeepSeekModel(DeepSeekConfig(api_key="sk-test"), client=client)


def _completion(
    *,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str = "stop",
    usage: Any = None,
) -> ChatCompletion:
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=tool_calls)
    return ChatCompletion(
        id="chatcmpl-test",
        choices=[Choice(index=0, finish_reason=finish_reason, message=message)],
        created=1700000000,
        model="deepseek-chat",
        object="chat.completion",
        usage=usage,
    )


def _chunk(
    *,
    content: str | None = None,
    tool_calls: list[ChoiceDeltaToolCall] | None = None,
    finish_reason: str | None = None,
    usage: Any = None,
) -> ChatCompletionChunk:
    delta = ChoiceDelta(content=content, tool_calls=tool_calls)
    choice = ChunkChoice(index=0, delta=delta, finish_reason=finish_reason)
    return ChatCompletionChunk(
        id="chatcmpl-chunk",
        choices=[choice],
        created=1700000000,
        model="deepseek-chat",
        object="chat.completion.chunk",
        usage=usage,
    )


@pytest.mark.parametrize("stream", [False, True])
async def test_unknown_usage_and_per_request_cap(stream: bool) -> None:
    data = (
        _aiter([_chunk(content="ok", finish_reason="stop")])
        if stream
        else _completion(content="ok")
    )
    stub = _StubClient(data)
    model = _make_model(stub)
    assert model.destination == ""
    messages = [UserMessage(content="测试")]
    if stream:
        events = [event async for event in model.stream(messages, max_tokens=21)]
        response = events[-1].response
    else:
        response = await model.complete(messages, max_tokens=21)
    assert response.usage.total_tokens is None
    assert stub.completions.last_kwargs["max_tokens"] == 21


async def test_complete_returns_text_and_usage() -> None:
    usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    stub = _StubClient(_completion(content="你好", usage=usage))
    model = _make_model(stub)

    response = await model.complete(
        [SystemMessage(content="你是助手"), UserMessage(content="你好")]
    )

    assert stub.completions.last_kwargs is not None
    assert stub.completions.last_kwargs["model"] == "deepseek-chat"
    assert stub.completions.last_kwargs["messages"] == [
        {"role": "system", "content": "你是助手"},
        {"role": "user", "content": "你好"},
    ]
    assert "stream" not in stub.completions.last_kwargs
    assert response.content == "你好"
    assert response.finish_reason == "stop"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 5
    assert response.usage.total_tokens == 15
    assert response.model == "deepseek-chat"


async def test_complete_converts_tool_history_and_tool_schema() -> None:
    stub = _StubClient(_completion(content=None))
    model = _make_model(stub)
    tools = [
        ToolSpec(
            name="lookup",
            description="查询资料",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        )
    ]
    messages = [
        UserMessage(content="查一下 EverMind"),
        AssistantMessage(
            tool_calls=[ToolCall(id="call_1", name="lookup", arguments={"query": "EverMind"})]
        ),
        ToolMessage(tool_call_id="call_1", content='{"ok": true}'),
    ]

    await model.complete(messages, tools=tools)

    kwargs = stub.completions.last_kwargs
    assert kwargs is not None
    assert kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "查询资料",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
    ]
    assistant = kwargs["messages"][1]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["name"] == "lookup"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"query": "EverMind"}
    assert kwargs["messages"][2] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"ok": true}',
    }


async def test_complete_parses_tool_call_response() -> None:
    raw_call = ChatCompletionMessageFunctionToolCall(
        id="call_1",
        type="function",
        function=Function(name="lookup", arguments='{"query": "EverMind"}'),
    )
    stub = _StubClient(_completion(tool_calls=[raw_call], finish_reason="tool_calls"))
    model = _make_model(stub)

    response = await model.complete([UserMessage(content="查一下")])

    assert response.content == ""
    assert response.tool_calls == [
        ToolCall(id="call_1", name="lookup", arguments={"query": "EverMind"})
    ]
    assert response.finish_reason == "tool_calls"


async def test_complete_rejects_invalid_tool_arguments() -> None:
    raw_call = ChatCompletionMessageFunctionToolCall(
        id="call_1",
        type="function",
        function=Function(name="lookup", arguments="not-json"),
    )
    stub = _StubClient(_completion(tool_calls=[raw_call], finish_reason="tool_calls"))
    model = _make_model(stub)

    with pytest.raises(ModelResponseError) as exc_info:
        await model.complete([UserMessage(content="查一下")])

    assert "lookup" in str(exc_info.value)
    assert "not-json" not in str(exc_info.value)


async def test_stream_accumulates_text_and_tool_call_fragments() -> None:
    usage = CompletionUsage.model_validate(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 3,
            "prompt_cache_miss_tokens": 7,
        }
    )
    chunks = [
        _chunk(content="你"),
        _chunk(
            content="好",
            tool_calls=[
                ChoiceDeltaToolCall(
                    index=0,
                    id="call_1",
                    type="function",
                    function=ChoiceDeltaToolCallFunction(name="lookup", arguments='{"query":'),
                )
            ],
        ),
        _chunk(
            tool_calls=[
                ChoiceDeltaToolCall(
                    index=0,
                    function=ChoiceDeltaToolCallFunction(arguments='"EverMind"}'),
                )
            ]
        ),
        _chunk(finish_reason="tool_calls", usage=usage),
    ]
    stub = _StubClient(_aiter(chunks))
    model = _make_model(stub)

    events = [
        event
        async for event in model.stream(
            [UserMessage(content="查一下")],
            tools=[ToolSpec(name="lookup")],
        )
    ]

    assert stub.completions.last_kwargs is not None
    assert stub.completions.last_kwargs["stream"] is True
    assert stub.completions.last_kwargs["stream_options"] == {"include_usage": True}

    text_events = [event for event in events if isinstance(event, TextDelta)]
    assert [event.text for event in text_events] == ["你", "好"]

    delta_events = [event for event in events if isinstance(event, ToolCallDelta)]
    assert len(delta_events) == 2
    assert delta_events[0].id == "call_1"
    assert delta_events[0].name == "lookup"
    assert delta_events[0].arguments_delta == '{"query":'
    assert delta_events[1].arguments_delta == '"EverMind"}'

    completed = events[-1]
    assert isinstance(completed, StreamCompleted)
    assert completed.response.content == "你好"
    assert completed.response.tool_calls == [
        ToolCall(id="call_1", name="lookup", arguments={"query": "EverMind"})
    ]
    assert completed.response.finish_reason == "tool_calls"
    assert completed.response.model == "deepseek-chat"
    assert completed.response.usage.input_tokens == 10
    assert completed.response.usage.cache_hit_tokens == 3
    assert completed.response.usage.cache_miss_tokens == 7


async def test_stream_does_not_parse_incomplete_json_early() -> None:
    chunks = [
        _chunk(
            tool_calls=[
                ChoiceDeltaToolCall(
                    index=0,
                    id="call_1",
                    function=ChoiceDeltaToolCallFunction(name="lookup", arguments='{"query":'),
                )
            ]
        ),
        _chunk(finish_reason="tool_calls"),
    ]
    model = _make_model(_StubClient(_aiter(chunks)))

    received: list[Any] = []
    with pytest.raises(ModelResponseError):
        async for event in model.stream([UserMessage(content="查一下")]):
            received.append(event)

    assert any(isinstance(event, ToolCallDelta) for event in received)


async def test_provider_errors_are_mapped() -> None:
    request = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    cases: list[tuple[Exception, type[Exception]]] = [
        (openai.APITimeoutError(request=request), ModelTimeoutError),
        (
            openai.AuthenticationError(
                "invalid key",
                response=httpx2.Response(401, request=request),
                body=None,
            ),
            ModelAuthenticationError,
        ),
        (
            openai.RateLimitError(
                "rate limited",
                response=httpx2.Response(429, request=request),
                body=None,
            ),
            ModelRateLimitError,
        ),
    ]

    for error, expected in cases:
        model = _make_model(_raising_client(error))
        with pytest.raises(expected):
            await model.complete([UserMessage(content="hi")])


def _raising_client(error: Exception) -> SimpleNamespace:
    class _RaisingCompletions:
        async def create(self, **_kwargs: Any) -> Any:
            raise error

    return SimpleNamespace(chat=SimpleNamespace(completions=_RaisingCompletions()))

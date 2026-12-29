"""模型层与工具层的离线集成测试，先单测协议，再经 Agent 驱动。

用脚本化的假 SDK 客户端驱动真实的 DeepSeekModel、ToolRegistry、ToolExecutor 与
内置文件工具，验证：提供 Schema → 模拟模型返回 ToolCall → Executor 执行 →
工具结果消息回填 → 模型最终响应。不访问网络。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage

from evermind.core import Agent, Session
from evermind.core.permission import PermissionPolicy
from evermind.core.types import (
    AssistantMessage,
    RunLimits,
    RunStatus,
    SystemMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from evermind.models.deepseek import DeepSeekConfig, DeepSeekModel
from evermind.tools import ToolExecutor, ToolRegistry
from evermind.tools.builtin import create_filesystem_tools


class _ScriptedCompletions:
    """按顺序返回预设响应的假 chat.completions 资源，并记录每次请求参数。"""

    def __init__(self, responses: list[ChatCompletion]) -> None:
        self._responses = responses
        self.requests: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> ChatCompletion:
        self.requests.append(kwargs)
        return self._responses.pop(0)


class _StubClient:
    def __init__(self, responses: list[ChatCompletion]) -> None:
        self.completions = _ScriptedCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _completion(
    *,
    content: str | None = None,
    tool_calls: list[ChatCompletionMessageFunctionToolCall] | None = None,
    finish_reason: str = "stop",
) -> ChatCompletion:
    message = ChatCompletionMessage(role="assistant", content=content, tool_calls=tool_calls)
    return ChatCompletion(
        id="chatcmpl-roundtrip",
        choices=[Choice(index=0, finish_reason=finish_reason, message=message)],
        created=1700000000,
        model="deepseek-chat",
        object="chat.completion",
        usage=CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def test_model_tool_roundtrip_with_scripted_sdk(tmp_path: Path) -> None:
    expected_content = "EverMind 集成测试文件内容 42"
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "hello.txt").write_text(expected_content, encoding="utf-8")

    registry = ToolRegistry(create_filesystem_tools(tmp_path))
    executor = ToolExecutor(registry)
    tool_specs = registry.export_specs()

    raw_tool_call = ChatCompletionMessageFunctionToolCall(
        id="call_1",
        type="function",
        function=Function(
            name="read_file",
            arguments=json.dumps({"path": "notes/hello.txt"}),
        ),
    )
    final_text = f"文件内容是：{expected_content}"
    stub_client = _StubClient(
        [
            _completion(tool_calls=[raw_tool_call], finish_reason="tool_calls"),
            _completion(content=final_text, finish_reason="stop"),
        ]
    )
    model = DeepSeekModel(DeepSeekConfig(api_key="sk-test"), client=stub_client)

    messages: list[Any] = [
        SystemMessage(content="需要读取文件时必须调用提供的工具。"),
        UserMessage(content="请读取 notes/hello.txt 并告诉我内容。"),
    ]

    # 第一轮：提供工具 Schema，模拟模型返回 ToolCall。
    first = await model.complete(messages, tools=tool_specs)

    assert first.finish_reason == "tool_calls"
    assert first.content == ""
    assert first.tool_calls == [
        ToolCall(id="call_1", name="read_file", arguments={"path": "notes/hello.txt"})
    ]

    first_request = stub_client.completions.requests[0]
    assert [tool["function"]["name"] for tool in first_request["tools"]] == [
        "read_file",
        "list_directory",
    ]
    assert first_request["tools"][0]["function"]["parameters"]["required"] == ["path"]

    # 中间执行：用 Executor 执行 ToolCall，并把结果作为 ToolMessage 回填历史。
    messages.append(AssistantMessage(content=first.content, tool_calls=first.tool_calls))
    for call in first.tool_calls:
        tool_message = await executor.execute(call)
        assert isinstance(tool_message, ToolMessage)
        assert tool_message.tool_call_id == call.id
        assert tool_message.content == expected_content
        messages.append(tool_message)

    # 第二轮：模型收到工具结果，返回最终回答。
    final = await model.complete(messages, tools=tool_specs)

    assert final.finish_reason == "stop"
    assert final.content == final_text
    assert final.tool_calls == []

    second_request = stub_client.completions.requests[1]
    sent_messages = second_request["messages"]
    assert sent_messages[0] == {"role": "system", "content": "需要读取文件时必须调用提供的工具。"}
    assert sent_messages[1] == {"role": "user", "content": "请读取 notes/hello.txt 并告诉我内容。"}
    assert sent_messages[2]["role"] == "assistant"
    assert sent_messages[2]["tool_calls"][0]["id"] == "call_1"
    assert sent_messages[2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(sent_messages[2]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "notes/hello.txt"
    }
    assert sent_messages[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": expected_content,
    }
    assert [tool["function"]["name"] for tool in second_request["tools"]] == [
        "read_file",
        "list_directory",
    ]
    assert len(stub_client.completions.requests) == 2


async def test_agent_with_deepseek_adapter_and_fake_endpoint(tmp_path: Path) -> None:
    """实际适配器、权限、限额、文件失败和回填，只有 SDK 的网络端被替换。"""
    call = ChatCompletionMessageFunctionToolCall(
        id="a",
        type="function",
        function=Function(name="read_file", arguments='{"path":"missing.txt"}'),
    )
    stub = _StubClient(
        [
            _completion(tool_calls=[call], finish_reason="tool_calls"),
            _completion(content="无法核实"),
        ]
    )
    stub.base_url = "https://example.test/"
    model = DeepSeekModel(DeepSeekConfig(api_key="test"), client=stub)
    assert model.destination == "https://example.test"
    blocked = await Agent(model).run("q")
    assert blocked.error == "model_denied" and not stub.completions.requests
    session = Session()
    agent = Agent(
        model,
        registry=ToolRegistry(create_filesystem_tools(tmp_path)),
        limits=RunLimits(max_total_tokens=4096),
        policy=PermissionPolicy(
            allowed_tools=frozenset({"read_file"}),
            destination=model.destination,
            request_rule=lambda _: True,
        ),
    )
    result = await agent.run("q", session=session)
    assert result.status == RunStatus.COMPLETED and result.usage.total_tokens == 30
    first, second = stub.completions.requests
    assert [s["function"]["name"] for s in first["tools"]] == ["read_file"]
    assert 0 < second["max_tokens"] < first["max_tokens"] < 4096
    assert set(second["messages"][-1]) == {"role", "tool_call_id", "content"}
    assert session.messages[2].error_kind == "tool_error"

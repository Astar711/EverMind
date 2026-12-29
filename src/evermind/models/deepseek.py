"""DeepSeek 模型适配器（OpenAI 兼容 Chat Completions API）。

职责：把 `core.types` 的统一消息/工具转换为 DeepSeek（OpenAI 兼容）格式，
通过 `AsyncOpenAI` 发起请求，再把响应转换回统一的 `ModelResponse` / `StreamEvent`。
对上层只暴露 `core.types.ModelClient`；OpenAI SDK 的类型与异常不越过本模块。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, SecretStr

from evermind.core.types import (
    AssistantMessage,
    Message,
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelRateLimitError,
    ModelResponse,
    ModelResponseError,
    ModelTimeoutError,
    StreamCompleted,
    StreamEvent,
    SystemMessage,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    ToolSpec,
    Usage,
    UserMessage,
)

# 首轮默认值；可通过 DeepSeekConfig 或环境变量覆盖（见 factory.py）。
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"


class DeepSeekConfig(BaseModel):
    """DeepSeek 适配器的显式配置；密钥以 SecretStr 保存，避免打印泄露。"""

    api_key: SecretStr  # 真实密钥只在创建 SDK 客户端时取出，不参与日志/异常输出
    model: str = Field(default=DEFAULT_MODEL, min_length=1)
    base_url: str = Field(default=DEFAULT_BASE_URL, min_length=1)
    timeout_seconds: float = Field(default=60.0, gt=0)  # 单位：秒，必须大于 0


class DeepSeekModel:
    """通过 OpenAI SDK 调用 DeepSeek 的 `ModelClient` 实现。"""

    def __init__(self, config: DeepSeekConfig, *, client: AsyncOpenAI | None = None) -> None:
        self._config = config
        # client 可注入：生产环境用真实 AsyncOpenAI，单元测试传入假客户端即可离线验证。
        # max_retries=0：不在适配层隐藏重试，失败直接暴露，便于观察与后续统一处理。
        self._client = client or AsyncOpenAI(
            api_key=config.api_key.get_secret_value(),
            base_url=config.base_url,
            timeout=config.timeout_seconds,
            max_retries=0,
        )

    @property
    def config(self) -> DeepSeekConfig:
        """只读配置；`api_key` 为 SecretStr，不会以明文出现在 repr 中。"""
        return self._config

    @property
    def destination(self) -> str:
        """读取实际客户端的地址，注入客户端未声明地址时拒绝经 Agent 外发。"""
        return str(getattr(self._client, "base_url", "") or "").rstrip("/")

    async def complete(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        """发起一次非流式调用，返回完整响应。

        流程：core 类型转 OpenAI 请求体 → SDK 请求 → 响应转回 ModelResponse。
        SDK 异常在这里统一翻译成 core.types 的自研异常，并用 from 保留原始 cause。
        """
        payload = self._build_request(messages, tools, max_tokens)
        try:
            response = await self._client.chat.completions.create(**payload)
        except Exception as exc:
            if isinstance(exc, ModelError):
                raise
            raise _translate_error(exc) from exc
        return self._parse_response(response)

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """发起流式调用，逐块产出事件，最后产出 StreamCompleted。

        文本分片（TextDelta）立即上抛；工具调用分片（ToolCallDelta）只按 index 累积，
        直到流结束才解析完整 JSON 并组装进 StreamCompleted 的 ModelResponse。
        """
        payload = self._build_request(messages, tools, max_tokens)
        payload["stream"] = True
        # 请求最后一个块携带 token 用量（DeepSeek 支持该 OpenAI 兼容选项）。
        payload["stream_options"] = {"include_usage": True}

        try:
            events = await self._client.chat.completions.create(**payload)
            # 以下累加器都在整个流结束时才汇总成最终响应。
            content_parts: list[str] = []
            # 多个工具调用可能交错到达，用 index 区分；每项暂存 id/name/arguments 原始字符串。
            tool_call_parts: dict[int, dict[str, str]] = {}
            finish_reason: str | None = None
            usage = Usage()
            model: str | None = None

            async for chunk in events:
                chunk_model = getattr(chunk, "model", None)
                if chunk_model:
                    model = chunk_model
                # 用量先于 choices 处理：OpenAI 风格可能给一个 choices 为空的纯 usage 块，
                # DeepSeek 原生则在最后一个带 finish_reason 的块里给 usage。
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = _convert_usage(chunk_usage)

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue  # usage-only 块没有增量内容
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                if delta is not None:
                    text = getattr(delta, "content", None)
                    if text:
                        # 文本分片立即产出，调用方可以边收边显示。
                        content_parts.append(text)
                        yield TextDelta(text=text)

                    for raw_call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(raw_call, "index", None)
                        if index is None:
                            raise ModelResponseError("流式工具调用缺少 index")

                        # 首次见到某个 index 时创建累加槽；之后的分片都追加到同一槽里。
                        part = tool_call_parts.setdefault(
                            index, {"id": "", "name": "", "arguments": ""}
                        )
                        call_id = getattr(raw_call, "id", None)
                        if call_id:
                            part["id"] = call_id  # id 通常只在首个分片出现

                        function = getattr(raw_call, "function", None)
                        name_delta = getattr(function, "name", None) if function else None
                        arguments_delta = getattr(function, "arguments", None) if function else None
                        # 这里只做字符串拼接，不解析 JSON：分片可能是半截 JSON。
                        if name_delta:
                            part["name"] += name_delta
                        if arguments_delta:
                            part["arguments"] += arguments_delta

                        yield ToolCallDelta(
                            index=index,
                            id=call_id,
                            name=name_delta,
                            arguments_delta=arguments_delta or "",
                        )

                choice_finish_reason = getattr(choice, "finish_reason", None)
                if choice_finish_reason:
                    finish_reason = choice_finish_reason

            # 流已结束，此时每个工具调用的参数才是完整 JSON，统一解析成 dict。
            tool_calls = _assemble_stream_tool_calls(tool_call_parts)
        except Exception as exc:
            if isinstance(exc, ModelError):
                raise
            raise _translate_error(exc) from exc

        yield StreamCompleted(
            response=ModelResponse(
                content="".join(content_parts),
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                model=model,
            )
        )

    def _build_request(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] | None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """把 core 类型转换成 OpenAI 兼容的请求体（不含 stream 相关参数）。"""
        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": [_convert_message(message) for message in messages],
        }
        if tools:
            payload["tools"] = [_convert_tool(tool) for tool in tools]
        if max_tokens is not None:
            if max_tokens < 1:
                raise ValueError("max_tokens 必须为正数")
            payload["max_tokens"] = max_tokens
        return payload

    def _parse_response(self, response: Any) -> ModelResponse:
        """把 SDK 的完整响应转换成统一的 ModelResponse。

        使用 getattr 做防御式读取，缺少必要字段时抛出 ModelResponseError，
        而不是让 AttributeError 直接冒泡。
        """
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise ModelResponseError("模型响应缺少 choices")
        choice = choices[0]
        message = getattr(choice, "message", None)
        if message is None:
            raise ModelResponseError("模型响应缺少 message")

        tool_calls: list[ToolCall] = []
        # 响应里的 function.arguments 是 JSON 字符串，在这里一次性解析成 dict。
        for raw_call in getattr(message, "tool_calls", None) or []:
            call_id = getattr(raw_call, "id", None)
            function = getattr(raw_call, "function", None)
            name = getattr(function, "name", None) if function else None
            raw_arguments = getattr(function, "arguments", None) if function else None
            # id / name 是后续把工具结果对应回调用的必需信息，缺失即视为坏响应。
            if not isinstance(call_id, str) or not call_id:
                raise ModelResponseError("模型响应中的工具调用缺少 id")
            if not isinstance(name, str) or not name:
                raise ModelResponseError("模型响应中的工具调用缺少函数名")
            tool_calls.append(
                ToolCall(
                    id=call_id,
                    name=name,
                    arguments=_parse_tool_arguments(raw_arguments, name),
                )
            )

        return ModelResponse(
            content=getattr(message, "content", None) or "",
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None),
            usage=_convert_usage(getattr(response, "usage", None)),
            model=getattr(response, "model", None),
        )


def _convert_message(message: Message) -> dict[str, Any]:
    """把一条 core 消息转换成 OpenAI 兼容的 message 字典。"""
    if isinstance(message, SystemMessage):
        return {"role": "system", "content": message.content}
    if isinstance(message, UserMessage):
        return {"role": "user", "content": message.content}
    if isinstance(message, AssistantMessage):
        payload: dict[str, Any] = {"role": "assistant", "content": message.content}
        # 工具调用的参数要转回 JSON 字符串，因为 API 协议要求 arguments 是字符串。
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        return payload
    if isinstance(message, ToolMessage):
        # tool 消息通过 tool_call_id 关联到模型之前的某次工具调用。
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    raise TypeError(f"不支持的消息类型：{type(message).__name__}")


def _convert_tool(tool: ToolSpec) -> dict[str, Any]:
    """把 ToolSpec 转换成 OpenAI 的 tools 声明格式。"""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _parse_tool_arguments(raw: Any, tool_name: str) -> dict[str, Any]:
    """解析工具参数字符串；空参数视为空对象，非法 JSON 抛 ModelResponseError。

    错误信息只包含工具名，不包含原始参数内容，避免敏感数据进入异常/日志。
    """
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, str):
        raise ModelResponseError(f"工具 {tool_name} 的参数不是字符串")
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelResponseError(f"工具 {tool_name} 的参数不是合法 JSON") from exc
    if not isinstance(arguments, dict):
        raise ModelResponseError(f"工具 {tool_name} 的参数必须是 JSON 对象")
    return arguments


def _assemble_stream_tool_calls(parts: dict[int, dict[str, str]]) -> list[ToolCall]:
    """把流式累积的工具调用分片组装成 ToolCall 列表（按 index 排序）。"""
    tool_calls: list[ToolCall] = []
    for index in sorted(parts):
        part = parts[index]
        if not part["id"]:
            raise ModelResponseError("流式工具调用缺少 id")
        if not part["name"]:
            raise ModelResponseError("流式工具调用缺少函数名")
        tool_calls.append(
            ToolCall(
                id=part["id"],
                name=part["name"],
                arguments=_parse_tool_arguments(part["arguments"], part["name"]),
            )
        )
    return tool_calls


def _convert_usage(raw: Any) -> Usage:
    """把 SDK 的 usage 对象转换成统一的 Usage。

    DeepSeek 额外提供缓存命中/未命中 token，推理模型还提供 reasoning_tokens；
    这些字段不存在时保持 None（未知），而不是伪造为 0。
    """
    if raw is None:
        return Usage()
    completion_details = getattr(raw, "completion_tokens_details", None)
    reasoning_tokens = (
        getattr(completion_details, "reasoning_tokens", None) if completion_details else None
    )
    return Usage(
        input_tokens=getattr(raw, "prompt_tokens", None),
        output_tokens=getattr(raw, "completion_tokens", None),
        total_tokens=getattr(raw, "total_tokens", None),
        cache_hit_tokens=getattr(raw, "prompt_cache_hit_tokens", None),
        cache_miss_tokens=getattr(raw, "prompt_cache_miss_tokens", None),
        reasoning_tokens=reasoning_tokens,
    )


def _translate_error(exc: Exception) -> ModelError:
    """把 OpenAI SDK 异常翻译成 core.types 的自研异常。

    注意判断顺序：APITimeoutError 是 APIConnectionError 的子类，
    AuthenticationError / RateLimitError 是 APIStatusError 的子类，
    必须先匹配更具体的类型。原始异常由调用方通过 `raise ... from exc` 保留。
    """
    if isinstance(exc, openai.AuthenticationError):
        return ModelAuthenticationError("DeepSeek 认证失败，请检查 DEEPSEEK_API_KEY 是否有效")
    if isinstance(exc, openai.RateLimitError):
        return ModelRateLimitError("DeepSeek 请求被限流（HTTP 429），请稍后重试")
    if isinstance(exc, openai.APITimeoutError):
        return ModelTimeoutError("DeepSeek 请求超时")
    if isinstance(exc, openai.APIConnectionError):
        return ModelConnectionError("无法连接 DeepSeek API，请检查网络或 DEEPSEEK_BASE_URL")
    if isinstance(exc, openai.APIStatusError):
        status = getattr(exc, "status_code", "unknown")
        detail = getattr(exc, "message", "") or "未知错误"
        return ModelAPIError(f"DeepSeek API 错误（HTTP {status}）：{detail}")
    if isinstance(exc, openai.OpenAIError):
        return ModelAPIError("DeepSeek SDK 调用失败")
    return ModelAPIError(f"模型调用失败：{type(exc).__name__}")

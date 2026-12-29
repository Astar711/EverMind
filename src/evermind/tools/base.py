"""工具系统的核心契约：Tool 对象、Schema 生成、结果与错误类型。

本模块只定义“工具是什么”，不做工具注册、执行调度、超时控制或模型调用；
只依赖 core/types.py 与 Pydantic，不依赖任何模型 Provider。
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, JsonValue

from evermind.core.types import ToolSpec

__all__ = ["Tool", "ToolError", "ToolResult", "normalize_result"]

# 与 OpenAI / DeepSeek 的函数名限制保持一致：字母或下划线开头，最长 64 字符。
_TOOL_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$")


class ToolError(Exception):
    """预期内的工具业务错误（如文件不存在、路径越界）。

    消息会作为失败结果内容交给模型，因此只应包含可安全展示的信息；
    程序 bug 等内部错误应使用其他异常类型，由上层直接暴露，不要转成 ToolError。
    """


@dataclass(frozen=True, slots=True)
class ToolResult:
    """一次工具执行的统一结果，与具体模型协议无关（不含 tool_call_id）。"""

    content: str
    is_error: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise TypeError("ToolResult.content 必须是字符串")
        if not isinstance(self.is_error, bool):
            raise TypeError("ToolResult.is_error 必须是布尔值")


@dataclass(frozen=True, slots=True)
class Tool[ArgsT: BaseModel]:
    """一个工具的完整定义：元数据 + Pydantic 参数模型 + 异步执行函数。

    依赖（如授权根目录）通过闭包或偏函数注入 `execute`，不放进 Tool 字段；
    模型只会看到 `to_spec()` 生成的声明，看不到执行函数。
    """

    name: str
    description: str
    args_model: type[ArgsT]
    execute: Callable[[ArgsT], Awaitable[ToolResult | JsonValue]]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _TOOL_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                f"工具名称必须符合 ^[A-Za-z_][A-Za-z0-9_-]{{0,63}}$（当前：{self.name!r}）"
            )
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("工具描述不能为空；模型依赖描述判断何时调用工具")
        if not isinstance(self.args_model, type) or not issubclass(self.args_model, BaseModel):
            raise TypeError("args_model 必须是 pydantic.BaseModel 的子类")
        if self.args_model.model_config.get("extra") != "forbid":
            raise ValueError(
                '工具参数模型必须设置 model_config = ConfigDict(extra="forbid")，'
                "否则模型多传的参数会被静默忽略"
            )
        if not callable(self.execute):
            raise TypeError("execute 必须是可调用对象（异步函数）")

    def to_spec(self) -> ToolSpec:
        """生成给模型看的工具声明。

        JSON Schema 与参数校验共用同一个 args_model，保证两者始终一致。
        """
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.args_model.model_json_schema(),
        )

    def parse_arguments(self, arguments: Mapping[str, Any]) -> ArgsT:
        """用 args_model 校验模型传来的参数；非法参数抛 pydantic.ValidationError。"""
        return self.args_model.model_validate(dict(arguments))


def normalize_result(value: Any) -> ToolResult:
    """把工具执行函数的返回值归一为 ToolResult。

    允许返回：
    - ToolResult：原样使用；
    - str：作为 content；
    - 其他 JSON 可序列化值（dict/list/number/bool/None）：序列化为 JSON 文本。

    不可 JSON 序列化的对象属于工具实现 bug，抛 TypeError 向上暴露，不伪装成模型可恢复的错误。
    """
    if isinstance(value, ToolResult):
        return value
    if isinstance(value, str):
        return ToolResult(content=value)
    try:
        return ToolResult(content=json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise TypeError("工具返回值必须是 ToolResult、str 或 JSON 可序列化值") from exc

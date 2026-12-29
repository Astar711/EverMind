"""受信的生命周期回调。只提供快照和否决权，不提供提权或改写运行状态的入口。"""

from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from inspect import isawaitable

from .types import Message, ModelResponse, RunState, ToolCall, ToolMessage, ToolSpec


class Stage(StrEnum):
    BEFORE_RUN = "before_run"
    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    AFTER_RUN = "after_run"


@dataclass(frozen=True, slots=True)
class HookContext:
    stage: Stage
    state: RunState
    messages: tuple[Message, ...] = ()
    tools: tuple[ToolSpec, ...] = ()
    response: ModelResponse | None = None
    call: ToolCall | None = None
    result: ToolMessage | None = None


type Hook = Callable[[HookContext], bool | None | Awaitable[bool | None]]


class HookError(Exception):
    """必要干预失败时终止，禁止继续执行未经检查的动作。"""


class Hooks:
    def __init__(self) -> None:
        self._callbacks: dict[Stage, list[Hook]] = {}
        self.cleanup_failures = 0

    def add(self, stage: Stage, callback: Hook) -> None:
        self._callbacks.setdefault(stage, []).append(callback)

    async def allow(self, context: HookContext) -> bool:
        """False 阻止本动作，None/True 继续后续检查。结束通知无法撤销已提交的动作。"""
        for callback in tuple(self._callbacks.get(context.stage, ())):
            try:
                decision = callback(deepcopy(context))
                if isawaitable(decision):
                    decision = await decision
            except Exception as exc:
                raise HookError from exc
            if decision is False:
                return False
            if decision is not True and decision is not None:
                raise HookError
        return True

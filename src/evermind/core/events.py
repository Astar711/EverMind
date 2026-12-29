"""进程内观察接口。事件不携带原文、模型生成的 ID、参数或原始异常。"""

from asyncio import CancelledError
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from .types import RunStatus


class EventKind(StrEnum):
    RUN_STARTED = "run_started"
    TURN_STARTED = "turn_started"
    MODEL_STARTED = "model_started"
    TEXT_DELTA = "text_delta"
    MODEL_FINISHED = "model_finished"
    MODEL_BLOCKED = "model_blocked"
    TOOL_REQUESTED = "tool_requested"
    TOOL_BLOCKED = "tool_blocked"
    TOOL_STARTED = "tool_started"
    TOOL_FINISHED = "tool_finished"
    TURN_FINISHED = "turn_finished"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True, slots=True)
class AgentEvent:
    kind: EventKind
    run_id: str
    session_id: str
    seq: int
    turn: int
    status: RunStatus
    elapsed_ms: int
    outcome: str | None = None
    # 对外仅发布已授权的注册名与本轮序号，避免透传模型生成的参数。
    tool: str | None = None
    index: int | None = None
    chars: int | None = None
    total_tokens: int | None = None


type Observer = Callable[[AgentEvent], None]


class EventBus:
    """同步、按注册顺序通知快速观察者。耗时处理应由观察者自行入队。"""

    def __init__(self) -> None:
        self._observers: list[Observer] = []
        self.failures = 0

    def subscribe(self, observer: Observer) -> Callable[[], None]:
        self._observers.append(observer)

        def unsubscribe() -> None:
            if observer in self._observers:
                self._observers.remove(observer)

        return unsubscribe

    def publish(self, event: AgentEvent) -> None:
        for observer in tuple(self._observers):
            try:
                observer(event)
            except (Exception, CancelledError):
                # 此处是同步回调，无 await。观察者自行抛出的取消不属于宿主协程。
                # 避免把订阅者的异常正文或资料写入公共日志。
                self.failures += 1

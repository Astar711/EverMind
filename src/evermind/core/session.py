"""内存会话按用户提问分组，只有当前 Run 可以提交消息。"""

from collections.abc import Iterator
from copy import deepcopy
from uuid import uuid4

from .types import AssistantMessage, Message, ToolMessage, UserMessage


class Session:
    def __init__(self) -> None:
        self._id = uuid4().hex
        self._active: str | None = None
        self._history: list[list[Message]] = []

    @property
    def session_id(self) -> str:
        return self._id

    @property
    def active_run_id(self) -> str | None:
        return self._active

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(deepcopy(msg) for group in self._history for msg in group)

    def begin(self, run_id: str, prompt: str) -> None:
        if self._active is not None:
            raise RuntimeError("该会话已有运行中的请求")
        if not run_id or not prompt.strip():
            raise ValueError("运行 ID 和用户输入不能为空")
        self._active = run_id
        self._history.append([UserMessage(content=prompt)])

    def _check_owner(self, run_id: str) -> None:
        if not run_id or self._active != run_id:
            raise RuntimeError("当前 Run 无权提交至该会话")

    def commit(
        self,
        run_id: str,
        assistant: AssistantMessage,
        results: tuple[ToolMessage, ...] = (),
    ) -> None:
        """整个工具组校验后一次性加入历史，取消时不会留下悬空调用。"""
        self._check_owner(run_id)
        ids = [call.id for call in assistant.tool_calls]
        if (
            len(set(ids)) != len(ids)
            or any(not key.strip() for key in ids)
            or ids != [result.tool_call_id for result in results]
        ):
            raise ValueError("工具请求与结果必须按唯一 ID 成组配对")
        self._history[-1].extend(deepcopy([assistant, *results]))

    def end(self, run_id: str) -> None:
        self._check_owner(run_id)
        self._active = None

    def recent_first(self) -> Iterator[tuple[Message, ...]]:
        """仅复制构造窗口实际访问的组，最近一次提问排在首位。"""
        for group in reversed(self._history):
            yield tuple(deepcopy(group))

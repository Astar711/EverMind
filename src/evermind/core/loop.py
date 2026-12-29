"""一次 Run 的唯一状态写入者。两种模型传输在完整响应处合流。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from time import monotonic
from uuid import uuid4

from evermind.tools import ToolExecutor, ToolRegistry

from .context import BudgetExceeded, ContextBuilder, ContextOverflow
from .events import AgentEvent, EventBus, EventKind
from .hooks import HookContext, HookError, Hooks, Stage
from .permission import ModelRequest, PermissionPolicy
from .session import Session
from .types import (
    AssistantMessage,
    ModelClient,
    ModelError,
    ModelResponse,
    ModelResponseError,
    ModelTimeoutError,
    RunLimits,
    RunResult,
    RunState,
    RunStatus,
    StreamCompleted,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolMessage,
    Usage,
)


class _Stop(Exception):
    def __init__(self, status: RunStatus, reason: str) -> None:
        self.status = status
        self.reason = reason


class AgentLoop:
    """一个对象只运行一次。计时使用单调时钟，所有终态经 run 统一提交。"""

    def __init__(
        self,
        *,
        model: ModelClient,
        registry: ToolRegistry,
        policy: PermissionPolicy,
        hooks: Hooks,
        events: EventBus,
        session: Session,
        system: str,
        context: ContextBuilder,
        limits: RunLimits,
        preview: Callable[[TextDelta], None] | None,
    ) -> None:
        self.model = model
        self.registry = registry
        self.executor = ToolExecutor(registry)
        self.policy = policy
        self.hooks = hooks
        self.events = events
        self.session = session
        self.system = system
        self.context = context
        self.limits = limits.model_copy(deep=True)
        self.preview = preview
        self.state = RunState(run_id=uuid4().hex, session_id=session.session_id)
        self._start = monotonic()
        self._deadline = self._start + limits.run_timeout_seconds
        self._run_timer: asyncio.Timeout | None = None
        self._cancelled = False
        self._worker: asyncio.Task[str] | None = None
        self._seq = 0

    def _elapsed(self) -> int:
        return int((monotonic() - self._start) * 1000)

    def _emit(self, kind: EventKind, **details) -> None:
        self._seq += 1
        s = self.state
        self.events.publish(
            AgentEvent(
                kind=kind,
                run_id=s.run_id,
                session_id=s.session_id,
                turn=s.turns,
                status=s.status,
                seq=self._seq,
                elapsed_ms=self._elapsed(),
                **details,
            )
        )

    def _run_expired(self) -> bool:
        # 用计时器识别已触发的超时，也用截止点拦截未及时调度的回调。
        return (
            self._run_timer is not None and self._run_timer.expired()
        ) or monotonic() >= self._deadline

    def cancel(self) -> bool:
        if self.state.status != RunStatus.RUNNING or self._cancelled or self._run_expired():
            return False
        self._cancelled = True
        # 同步回调发出的取消由最近的检查点接收，不取消宿主任务。
        if self._worker is not None and self._worker is not asyncio.current_task():
            self._worker.cancel()
        return True

    def _check(self) -> None:
        if self._cancelled:
            raise _Stop(RunStatus.CANCELLED, "user_cancelled")
        if self._run_expired():
            raise _Stop(RunStatus.TIMED_OUT, "run_timeout")

    async def _allow(self, stage: Stage, **kwargs) -> bool:
        self._check()
        allowed = await self.hooks.allow(HookContext(stage, self.state, **kwargs))
        self._check()
        return allowed

    async def run(self, prompt: str) -> RunResult:
        state = self.state
        self.session.begin(state.run_id, prompt)
        answer = ""
        status, reason = RunStatus.FAILED, "internal_error"
        try:
            self._emit(EventKind.RUN_STARTED)
            self._check()
            self._run_timer = asyncio.timeout(self._deadline - monotonic())
            async with self._run_timer:
                self._worker = asyncio.create_task(self._drive())
                content = await self._worker
            self._check()
            # 确认提交与设置终态之间没有 await，不给迟到信号改写结果的机会。
            self.session.commit(state.run_id, AssistantMessage(content=content))
            answer, status, reason = content, RunStatus.COMPLETED, None
        except asyncio.CancelledError:
            status, reason = RunStatus.CANCELLED, "user_cancelled"
            if not self._cancelled or asyncio.current_task().cancelling():
                reason = "task_cancelled"
                raise
        except _Stop as exc:
            status, reason = exc.status, exc.reason
        except (TimeoutError, ModelTimeoutError):
            status, reason = RunStatus.TIMED_OUT, "model_timeout"
        except BudgetExceeded:
            status, reason = RunStatus.BUDGET_EXHAUSTED, "token_budget"
        except ContextOverflow:
            reason = "context_overflow"
        except HookError:
            reason = "hook_error"
        except ModelResponseError:
            reason = "invalid_response"
        except ModelError:
            reason = "model_error"
        except Exception:
            # 私有异常可能含 API 凭据、路径和原文，绝不放进公开结果。
            reason = "internal_error"
        finally:
            if status != RunStatus.COMPLETED:
                if self._cancelled:
                    status, reason = RunStatus.CANCELLED, "user_cancelled"
                elif self._run_expired():
                    status, reason = RunStatus.TIMED_OUT, "run_timeout"
            state.status, state.error, state.duration_ms = status, reason, self._elapsed()
            self.session.end(state.run_id)
            self._emit(
                EventKind.RUN_FINISHED,
                outcome=reason or "success",
                total_tokens=state.usage.total_tokens,
            )
            # 结束回调只能做有界收尾，不能改变已提交的回答。
            try:
                async with asyncio.timeout(1):
                    await self.hooks.allow(HookContext(Stage.AFTER_RUN, state))
            except (HookError, TimeoutError):
                self.hooks.cleanup_failures += 1
        return RunResult(**state.model_dump(), content=answer)

    def _remaining(self) -> int | None:
        limit = self.limits.max_total_tokens
        if limit is None:
            return None
        if not self.state.turns:
            return limit
        used = self.state.usage.total_tokens
        if used is None:
            raise _Stop(RunStatus.FAILED, "usage_unknown")
        return limit - used

    async def _drive(self) -> str:
        if not await self._allow(Stage.BEFORE_RUN, messages=next(self.session.recent_first())):
            raise _Stop(RunStatus.FAILED, "run_blocked")
        while True:
            self._check()
            if self.state.turns >= self.limits.max_turns:
                raise _Stop(RunStatus.BUDGET_EXHAUSTED, "turn_budget")
            request = self.context.build(
                self.session,
                self.system,
                tuple(
                    s for s in self.registry.export_specs() if s.name in self.policy.allowed_tools
                ),
                getattr(self.model, "destination", ""),
                self._remaining(),
            )
            if (
                not await self._allow(
                    Stage.BEFORE_MODEL, messages=request.messages, tools=request.tools
                )
                or not self.policy.allows_model(request)
                or getattr(self.model, "destination", "") != request.destination
            ):
                self._emit(EventKind.MODEL_BLOCKED)
                raise _Stop(RunStatus.FAILED, "model_denied")
            self._check()
            self.state.turns += 1
            self._emit(EventKind.TURN_STARTED)
            try:
                response = await self._model_turn(request)
                remaining = self._remaining()
                if remaining is not None and remaining < 0:
                    raise BudgetExceeded
                if not response.tool_calls:
                    return response.content
                if remaining == 0:
                    raise BudgetExceeded
                if self.state.turns >= self.limits.max_turns:
                    raise _Stop(RunStatus.BUDGET_EXHAUSTED, "turn_budget")
                results = []
                for index, call in enumerate(response.tool_calls, start=1):
                    results.append(await self._tool(call, index))
                self._check()
                assistant = AssistantMessage(
                    content=response.content, tool_calls=response.tool_calls
                )
                self.session.commit(self.state.run_id, assistant, tuple(results))
            finally:
                self._emit(EventKind.TURN_FINISHED)

    async def _model_turn(self, request: ModelRequest) -> ModelResponse:
        self._check()
        self._emit(EventKind.MODEL_STARTED)
        outcome = "incomplete"
        response = None
        try:
            self._check()
            # 同步观察者在预检后可能触发配置更新。交给客户端前最后核对端点。
            if getattr(self.model, "destination", "") != request.destination:
                self._emit(EventKind.MODEL_BLOCKED)
                raise _Stop(RunStatus.FAILED, "model_denied")
            deadline = monotonic() + self.limits.model_timeout_seconds
            async with asyncio.timeout(self.limits.model_timeout_seconds) as timer:
                response = await self._receive(request)
            state = self.state
            state.usage = (
                response.usage.model_copy()
                if state.turns == 1
                else state.usage.plus(response.usage)
            )
            # 客户端可能捕获取消后才返回，迟到结果仍然计量，但不能执行或提交。
            if timer.expired() or monotonic() >= deadline:
                raise ModelTimeoutError("模型响应迟到")
            self._validate(response)
            outcome = "success"
        finally:
            if response is None:
                self.state.usage = Usage()
            self._emit(
                EventKind.MODEL_FINISHED,
                outcome=outcome,
                total_tokens=self.state.usage.total_tokens,
            )
        if not await self._allow(Stage.AFTER_MODEL, response=response):
            raise _Stop(RunStatus.FAILED, "response_blocked")
        return response

    @staticmethod
    def _validate(response: ModelResponse) -> None:
        if response.tool_calls:
            ids = [call.id for call in response.tool_calls]
            if (
                response.finish_reason != "tool_calls"
                or len(ids) != len(set(ids))
                or any(not call.id.strip() or not call.name.strip() for call in response.tool_calls)
            ):
                raise ModelResponseError("无效工具调用组")
        elif response.finish_reason != "stop" or not response.content.strip():
            raise ModelResponseError("未收到完整回答")

    async def _receive(self, request: ModelRequest) -> ModelResponse:
        options = {"tools": request.tools or None}
        if request.max_tokens is not None:
            options["max_tokens"] = request.max_tokens
        if self.preview is None:
            return await self.model.complete(request.messages, **options)

        stream = self.model.stream(request.messages, **options)
        complete = None
        try:
            async for chunk in stream:
                self._check()
                if complete is not None:
                    raise ModelResponseError("结束事件后仍有数据")
                if isinstance(chunk, TextDelta):
                    self.preview(chunk)
                    self._emit(EventKind.TEXT_DELTA, chars=len(chunk.text))
                elif isinstance(chunk, StreamCompleted):
                    complete = chunk.response
                elif not isinstance(chunk, ToolCallDelta):
                    raise ModelResponseError("未知分片类型")
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        if complete is None:
            raise ModelResponseError("流中断")
        return complete

    async def _tool(self, call: ToolCall, index: int) -> ToolMessage:
        self._check()
        self._emit(EventKind.TOOL_REQUESTED, index=index)
        accepted = await self._allow(Stage.BEFORE_TOOL, call=call)
        if not accepted or not self.policy.allows_tool(call):
            cause = "denied" if accepted else "blocked"
            self._emit(EventKind.TOOL_BLOCKED, index=index, outcome=cause)
            return ToolMessage(tool_call_id=call.id, content="工具请求未获授权", error_kind=cause)

        self._check()
        name = call.name if call.name in self.registry else None
        self._emit(EventKind.TOOL_STARTED, tool=name, index=index)
        outcome = "incomplete"
        try:
            self._check()
            self.state.tool_calls += 1
            result = await self.executor.execute(
                call,
                timeout_seconds=self.limits.tool_timeout_seconds,
            )
            outcome = result.error_kind or "success"
        finally:
            self._emit(EventKind.TOOL_FINISHED, tool=name, index=index, outcome=outcome)
        if not await self._allow(Stage.AFTER_TOOL, call=call, result=result):
            return ToolMessage(tool_call_id=call.id, content="工具结果受限", error_kind="blocked")
        return result

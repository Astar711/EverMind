"""可复用的 Agent。每次运行创建独立的 Loop，显式传入 Session 才复用历史。"""

import asyncio
from collections.abc import AsyncIterator, Callable

from evermind.tools import ToolRegistry

from .context import ContextBuilder
from .events import EventBus, Observer
from .hooks import Hooks
from .loop import AgentLoop
from .permission import PermissionPolicy
from .session import Session
from .types import ModelClient, RunLimits, RunResult, RunState, TextDelta


class Agent:
    def __init__(
        self,
        model: ModelClient,
        *,
        registry: ToolRegistry | None = None,
        system: str = "",
        policy: PermissionPolicy | None = None,
        hooks: Hooks | None = None,
        context: ContextBuilder | None = None,
        limits: RunLimits | None = None,
    ) -> None:
        self.model = model
        self.registry = registry if registry is not None else ToolRegistry()
        self.system = system
        self.policy = policy or PermissionPolicy()
        self.hooks = hooks or Hooks()
        self.context = context or ContextBuilder()
        self.limits = limits or RunLimits()
        self.events = EventBus()
        self._active: dict[str, AgentLoop] = {}

    def subscribe(self, observer: Observer) -> Callable[[], None]:
        return self.events.subscribe(observer)

    def state(self, run_id: str) -> RunState | None:
        loop = self._active.get(run_id)
        return loop.state.model_copy(deep=True) if loop else None

    def cancel(self, run_id: str) -> bool:
        loop = self._active.get(run_id)
        return loop.cancel() if loop else False

    async def _execute(
        self, prompt: str, session: Session | None, preview: Callable[[TextDelta], None] | None
    ) -> RunResult:
        loop = AgentLoop(
            model=self.model,
            registry=self.registry,
            policy=self.policy,
            hooks=self.hooks,
            events=self.events,
            session=session or Session(),
            system=self.system,
            context=self.context,
            limits=self.limits,
            preview=preview,
        )
        run_id = loop.state.run_id
        self._active[run_id] = loop
        try:
            return await loop.run(prompt)
        finally:
            del self._active[run_id]

    async def run(self, prompt: str, *, session: Session | None = None) -> RunResult:
        return await self._execute(prompt, session, None)

    async def stream(
        self, prompt: str, *, session: Session | None = None
    ) -> AsyncIterator[TextDelta | RunResult]:
        """仅当前调用者接收文本草稿。最终 RunResult 覆盖草稿，慢消费者可跳过预览。"""
        queue: asyncio.Queue[TextDelta | None] = asyncio.Queue(maxsize=65)

        def preview(chunk: TextDelta) -> None:
            if queue.qsize() < queue.maxsize - 1:
                queue.put_nowait(chunk)

        task = asyncio.create_task(self._execute(prompt, session, preview))
        task.add_done_callback(lambda _: queue.put_nowait(None))
        try:
            while (chunk := await queue.get()) is not None:
                yield chunk
            yield await task
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

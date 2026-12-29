from collections import OrderedDict
from dataclasses import dataclass, field

from evermind.core.events import AgentEvent, EventKind

_ALLOWED = frozenset(
    """
success incomplete blocked denied tool_error timeout invalid_arguments unknown_tool
model_denied model_error invalid_response model_timeout run_timeout internal_error
user_cancelled task_cancelled token_budget context_overflow turn_budget usage_unknown
hook_error response_blocked run_blocked
""".split()
)


@dataclass
class _Buffer:
    rows: list[dict] = field(default_factory=list)
    last: int = 0
    missing: int = 0
    dropped: int = 0
    chars: int = 0
    closed: bool = False


class Recorder:
    """Synchronous bounded event observer. Only retain whitelisted fields."""

    def __init__(self, tools=(), *, runs=32, capacity=256):
        if runs < 1 or capacity < 2:
            raise ValueError("运行数至少为 1，每次至少保留两个事件")
        self.tools = frozenset(tools)
        self.capacity, self.runs = capacity, runs
        self.buffers: OrderedDict[str, _Buffer] = OrderedDict()
        self.evicted = 0

    def __call__(self, event: AgentEvent) -> None:
        rid = event.run_id
        if rid not in self.buffers:
            if len(self.buffers) >= self.runs:
                key = next((k for k, v in self.buffers.items() if v.closed), None)
                if key is None:
                    self.evicted += 1
                    return
                del self.buffers[key]
                self.evicted += 1
            self.buffers[rid] = _Buffer()
        b = self.buffers[rid]
        if event.seq <= b.last or b.closed:
            return
        b.missing += event.seq - b.last - 1
        b.last = event.seq
        if event.kind == EventKind.TEXT_DELTA:
            b.chars += event.chars or 0
            return
        b.closed = event.kind == EventKind.RUN_FINISHED
        if len(b.rows) >= self.capacity - 1 and not b.closed:
            b.dropped += 1
            return
        b.rows.append(
            dict(
                seq=event.seq,
                turn=event.turn,
                kind=event.kind.value,
                status=event.status.value,
                ms=event.elapsed_ms,
                index=event.index,
                tool=event.tool if event.tool in self.tools else None,
                outcome=event.outcome if event.outcome in _ALLOWED else None,
                tokens=event.total_tokens,
            )
        )

    def take(self, run_id: str) -> dict:
        b = self.buffers.pop(run_id, None) or _Buffer()
        return dict(
            run_id=run_id,
            complete=b.closed and not (b.missing or b.dropped),
            missing=b.missing,
            dropped=b.dropped,
            chars=b.chars,
            events=b.rows,
        )

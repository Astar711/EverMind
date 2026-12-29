"""按轮投影上下文。只舍弃完整旧问答，当前提问与本次工具链不能静默截断。"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .permission import ModelRequest
from .session import Session
from .types import Message, SystemMessage, ToolSpec


class ContextOverflow(Exception):
    """本轮必需信息放不进输入窗口。"""


class BudgetExceeded(Exception):
    """本轮必需信息加至少一个输出 Token 已超出剩余预算。"""


def estimate_tokens(items: Sequence[Message | ToolSpec]) -> int:
    """按序列化 UTF-8 字节和封装余量估算，可注入实际模型的计数器。"""
    return sum(len(item.model_dump_json().encode("utf-8")) + 16 for item in items)


@dataclass(frozen=True, slots=True)
class ContextBuilder:
    # 这是应用设置的输入上限，已与生成区分开，不代表某款模型的窗口。
    max_input_tokens: int = 96_000
    count: Callable[[Sequence[Message | ToolSpec]], int] = estimate_tokens

    def build(
        self,
        session: Session,
        system: str,
        tools: tuple[ToolSpec, ...],
        destination: str,
        remaining: int | None,
    ) -> ModelRequest:
        prefix = (SystemMessage(content=system),) if system else ()
        used = self.count((*prefix, *tools))
        groups = []
        for group in session.recent_first():
            cost = self.count(group)
            if used + cost > self.max_input_tokens:
                if groups:
                    break
                raise ContextOverflow
            if remaining is not None and used + cost >= remaining:
                if groups:
                    break
                raise BudgetExceeded
            groups.append(group)
            used += cost
        if not groups:
            raise ValueError("缺少当前用户请求")
        messages = prefix + tuple(msg for group in reversed(groups) for msg in group)
        return ModelRequest(
            destination=destination,
            messages=messages,
            tools=tools,
            max_tokens=None if remaining is None else remaining - used,
        )

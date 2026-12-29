"""公共运行入口延迟加载，避免工具层导入 core.types 时形成循环。"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .agent import Agent
    from .session import Session

__all__ = ["Agent", "Session"]


def __getattr__(name: str):
    if name == "Agent":
        from .agent import Agent

        return Agent
    if name == "Session":
        from .session import Session

        return Session
    raise AttributeError(name)

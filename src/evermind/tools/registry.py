"""工具注册表：显式管理 Tool 对象，支持注册、查找、移除与 Schema 导出。

不负责工具执行、参数校验、超时控制、权限过滤或工具路由。
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from evermind.core.types import ToolSpec
from evermind.tools.base import Tool

__all__ = ["ToolRegistry"]


class ToolRegistry:
    """内存中的工具注册表，内部使用字典按工具名管理。"""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """注册一个工具；名称重复时抛出 ValueError，不覆盖已有工具。"""
        if not isinstance(tool, Tool):
            raise TypeError(f"只能注册 Tool 对象，收到：{type(tool).__name__}")
        if tool.name in self._tools:
            raise ValueError(f"工具名重复：{tool.name!r} 已经注册")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """按名称查找工具；找不到返回 None（未知工具名来自模型输出，属于正常情况）。"""
        return self._tools.get(name)

    def unregister(self, name: str) -> Tool:
        """移除并返回工具；不存在时抛出 KeyError。"""
        try:
            return self._tools.pop(name)
        except KeyError:
            raise KeyError(f"工具未注册：{name!r}") from None

    def list_tools(self) -> list[Tool]:
        """按注册顺序返回工具列表的副本，外部修改不影响注册表内部状态。"""
        return list(self._tools.values())

    def export_specs(self) -> list[ToolSpec]:
        """按注册顺序返回所有工具的声明，可直接传给 ModelClient。"""
        return [tool.to_spec() for tool in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

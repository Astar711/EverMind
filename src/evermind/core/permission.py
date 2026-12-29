"""默认拒绝。宿主提供可信适配器、工具及规则，模型与历史内容不能自授权限。"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from .types import Message, ToolCall, ToolSpec


@dataclass(frozen=True, slots=True)
class ModelRequest:
    destination: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...]
    max_tokens: int | None


@dataclass(frozen=True, slots=True)
class PermissionPolicy:
    """只信任宿主明确标为 local 的离线客户端。外发需地址匹配且本次内容获准。

    工具名白名单和资源规则取交集，工具自身仍须检查实际路径等资源。
    仅接受布尔 True，审批待定、规则异常及其他值都不放行。
    """

    allowed_tools: frozenset[str] = frozenset()
    tool_rule: Callable[[ToolCall], bool] | None = None
    destination: str = "local"
    request_rule: Callable[[ModelRequest], bool] | None = None

    def allows_tool(self, call: ToolCall) -> bool:
        if call.name not in self.allowed_tools:
            return False
        try:
            return self.tool_rule is None or self.tool_rule(deepcopy(call)) is True
        except Exception:
            return False

    def allows_model(self, request: ModelRequest) -> bool:
        if not request.destination or request.destination != self.destination:
            return False
        if self.request_rule is None:
            return self.destination == "local"
        try:
            return self.request_rule(deepcopy(request)) is True
        except Exception:
            return False

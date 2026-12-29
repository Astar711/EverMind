"""One approved HTTPS request to the host's configured compute endpoint. Never redirect."""

import base64
import http.client
import json
import os
import re
import ssl
from urllib.parse import urlsplit

from .runtime import _binary, _check_result, _compiled

ROUTE = "/v1/run"
MAX_BODY = 12_288
MAX_REPLY = 1024


def _credential(token: str) -> str:
    if not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", token):
        raise ValueError("需要 32 至 256 位 URL 安全字符的专用计算凭据")
    return "Bearer " + token


def run_remote(
    program: str,
    args: list[int],
    *,
    endpoint: str,
    token: str,
    approved: bool = False,
    function: str = "run",
) -> list[int]:
    """Only the compiled module, chosen export name and integers may leave this host."""
    if approved is not True:
        raise PermissionError("每次远程计算都须明确授权")
    if not endpoint or endpoint != os.environ.get("EVERMIND_WORKER_ENDPOINT"):
        raise PermissionError("远端地址与宿主允许的地址不匹配")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?/v1/run", endpoint):
        raise ValueError("地址必须是 HTTPS 服务的 /v1/run，不能包含凭据或查询参数")
    target = urlsplit(endpoint)
    if not target.hostname or target.port == 0:
        raise ValueError("服务地址无效")
    credential = _credential(token)
    binary = _binary(program)
    with _compiled(binary, args, function) as (_, _, expected):
        payload = json.dumps(
            dict(module=base64.b64encode(binary).decode("ascii"), args=args, function=function),
            separators=(",", ":"),
        ).encode()
    if len(payload) > MAX_BODY:
        raise ValueError("计算任务超出大小限制")
    client = http.client.HTTPSConnection(
        target.hostname, target.port, timeout=8, context=ssl.create_default_context()
    )
    try:
        client.request(
            "POST",
            ROUTE,
            body=payload,
            headers={"Content-Type": "application/json", "Authorization": credential},
        )
        response = client.getresponse()
        if response.status != 200 or response.getheader("Content-Type") != "application/json":
            raise ValueError("远端未成功完成计算，已停止")
        data = response.read(MAX_REPLY + 1)
        if len(data) > MAX_REPLY:
            raise ValueError("远端结果超限")
        obj = json.loads(data)
    except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeError, RecursionError):
        raise ValueError("远端计算失败，请检查服务与证书") from None
    finally:
        client.close()
    if not isinstance(obj, dict) or set(obj) != {"result"}:
        raise ValueError("远端响应格式错误")
    return _check_result(obj["result"], expected)

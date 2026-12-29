"""纯回环个人助理台。只接入本机资料库与已入库公开记录，浏览器不提供导入权限。"""

import asyncio
import json
import secrets
import sqlite3
import sys
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

__all__ = ["serve"]

_ROOT = Path(__file__).parent
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.css": ("app.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/brand.svg": ("brand.svg", "image/svg+xml"),
    "/landscape.svg": ("landscape.svg", "image/svg+xml"),
}
_MAX_BYTES = 32768
_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'"
)


def _action(d, body: dict):
    """只接受固定动作。用户传入的引用只能经库内查询解析。"""

    def text(key: str, default: str = "") -> str:
        value = body.get(key, default)
        if not isinstance(value, str) or len(value) > 6000:
            raise ValueError("字段无效或过长")
        return value.strip()

    def number():
        n = body.get("id")
        if type(n) is not int or not 0 < n < 2**63:
            raise ValueError("请选择有效记录")
        return n

    action = text("action")
    today = date.today().isoformat()
    if action == "overview":
        sources = d.kb.sources()
        alerts = d.monitor.inbox(unread_only=True)
        history = d.assistant.journal.list("web", limit=12)
        return dict(
            day=today,
            sources=sources,
            unread=len(alerts),
            alerts=alerts[:3],
            tasks=d.projects.reminders(today)[:3],
            history=[d.assistant.result(r["id"]) for r in history],
        )
    if action == "ask":
        return asyncio.run(
            d.assistant.ask(
                text("question"),
                session="web",
                mode=text("mode", "team"),
                tool_budget=body.get("tool_budget", 20),
                deep=body.get("deep") is True,
                source=text("source") or None,
            )
        )
    if action == "resolve":
        key = text("run")
        row = d.assistant.journal.load(key)
        if row["session"] != "web" or row["stage"] != "clarify" or row["status"] != "paused":
            raise ValueError("当前会话无此待澄清的问题")
        decline = body.get("decline", False)
        choice = text("clarify")
        if not choice and decline is not True:
            raise ValueError("请选择项目或跳过")
        return asyncio.run(d.assistant.resume(key, clarify=choice, decline=decline))
    if action in ("experiences", "propose_experience", "test_experience", "change_experience"):
        journal = d.assistant.journal

        def from_web(key):
            return journal.load(key)["session"] == "web"

        if action == "experiences":
            return [r for r in d.experience.list() if from_web(r["miss"]) and from_web(r["fix"])]
        if action == "propose_experience":
            miss, fix = text("miss"), text("fix")
            if not from_web(miss) or not from_web(fix):
                raise ValueError("只能在网页会话内选择纠正示例")
            return d.experience.propose(miss, fix, text("proof"))
        version = number()
        item = d.experience.show(version)
        if not (from_web(item["miss"]) and from_web(item["fix"])):
            raise ValueError("当前会话没有这条经验")
        if action == "test_experience":
            return d.experience.evaluate(version, text("positive"), text("negative"))
        return d.experience.change(
            version, text("operation"), confirmed=body.get("confirmed") is True, session="web"
        )
    if action == "reference":
        return d.assistant.get(text("ref"))
    if action == "trace":
        key = text("run")
        if d.assistant.journal.load(key)["session"] != "web":
            raise ValueError("当前会话无此记录")
        return d.assistant.journal.trace(key)
    if action == "library":
        return d.kb.search(text("query"), source=text("source") or None, limit=80)
    if action == "review":
        day = date.fromisoformat(text("day", today)).isoformat()
        return dict(
            events=d.review.events(day),
            report=d.review.report(day, corrected=body.get("corrected") is True),
        )
    if action in ("preference", "compare_preference"):
        from evermind.memory import BUILTINS

        key = text("key")
        if key not in BUILTINS:
            raise ValueError("网页只支持内置学习偏好")
        if action == "compare_preference":
            return d.memory.compare(key, text("day", today))
        return d.memory.set(
            key,
            text("value"),
            effective=text("effective") or None,
            until=text("until") or None,
            reason=text("reason"),
        )

    if action == "record":
        return d.review.record(
            text("day", today), text("action_text"), text("result"), status=text("status")
        )
    if action == "practice":
        return d.interviews.history()[:60]
    if action == "start":
        return d.interviews.start(text("topic"), text("role"), text("project"))
    if action == "retake":
        return d.interviews.start(retake=number())
    if action == "followup":
        return d.interviews.followup(number())
    if action == "answer":
        return d.interviews.answer(number(), text("answer"))
    if action == "result":
        return d.interviews.review(number())
    if action == "attention":
        engine = d.monitor.attention
        return dict(stats=engine.stats(), samples=engine.sample())
    if action == "label_attention":
        return d.monitor.attention.label(number(), text("expected"))
    if action == "set_attention":
        return d.monitor.attention.configure(text("mode"), confirmed=body.get("confirmed") is True)
    if action == "inbox":
        return dict(alerts=d.monitor.inbox(), report=d.monitor.report())
    if action == "unread":
        items = d.monitor.inbox(unread_only=True)
        return dict(count=len(items), latest=items[0]["alert_id"] if items else None)
    if action == "read":
        return d.monitor.mark_read(text("alert_id"))
    if action == "projects":
        return d.projects.list()
    if action == "project":
        return d.projects.show(text("name"))
    if action == "create":
        return d.projects.create(text("name"), text("goal"))
    if action == "task":
        return d.projects.add(text("name"), text("title"), text("due"))
    if action == "update":
        return d.projects.update(number(), text("status"), text("note"))
    if action == "decision":
        return d.projects.decide(text("name"), text("content"))
    raise ValueError("未知操作")


class _Handler(BaseHTTPRequestHandler):
    server_version = "EverMind"
    sys_version = ""
    timeout = 15

    def log_message(self, *args):
        # 请求行可能含参数，禁止写入终端。
        pass

    def _send(self, code: int, data: bytes = b"", mime: str = "text/plain"):
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, data, code: int = 200):
        self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def _trusted(self, post: bool = False) -> bool:
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get_all("Host", []) != [host]:
            return False
        if self.headers.get("Sec-Fetch-Site", "none") not in {"same-origin", "none"}:
            return False
        origins = self.headers.get_all("Origin", [])
        if post or origins:
            if origins != ["http://" + host]:
                return False
        if post:
            token = self.headers.get("X-EverMind", "")
            return token.isascii() and secrets.compare_digest(token, self.server.token)
        return True

    def do_GET(self):
        if not self._trusted():
            return self._send(403)
        if self.path not in _ASSETS:
            return self._send(404)
        name, mime = _ASSETS[self.path]
        contents = (_ROOT / name).read_bytes()
        if self.path == "/":
            contents = contents.replace(b"__TOKEN__", self.server.token.encode("ascii"))
        self._send(200, contents, mime)

    def do_POST(self):
        lengths = self.headers.get_all("Content-Length", [])
        if (
            len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or self.headers.get("Transfer-Encoding") is not None
        ):
            return self._send(HTTPStatus.BAD_REQUEST)
        if len(lengths[0]) > 6:
            return self._send(413)
        # Windows 关闭仍有未读内容的套接字时可能发送 RST，导致客户端收不到 4xx。
        # 仅排空有限的请求体，未授权数据不解析且不触碰数据库。
        length = int(lengths[0])
        raw = self.rfile.read(min(length, 2 * _MAX_BYTES))
        if length > _MAX_BYTES:
            return self._send(413)
        if not self._trusted(post=True):
            return self._send(403)
        if self.path != "/api":
            return self._send(404)
        if self.headers.get_content_type() != "application/json":
            return self._send(415)
        if len(raw) != length:
            return self._send(400)
        try:
            body = json.loads(raw.decode())
            if not isinstance(body, dict):
                raise ValueError
            json.dumps(body, ensure_ascii=False).encode()
        except (ValueError, RecursionError):
            return self._send(400)
        try:
            from evermind.desk import Desk

            with Desk(self.server.path) as desk:
                result = _action(desk, body)
            self._json({"data": result})
        except ValueError as exc:
            self._json({"error": str(exc) or "请检查输入内容"}, 400)
        except Exception:
            self._json({"error": "本地操作未完成，请稍后重试。"}, 500)


class _Server(ThreadingHTTPServer):
    def __init__(self, path: Path, port: int):
        self.token = secrets.token_urlsafe(32)
        self.path = path
        super().__init__(("127.0.0.1", port), _Handler)


def _watch(path: Path, stop: Event) -> None:
    """Only the host CLI may opt in. Never expose a scheduler trigger to browser requests."""
    from evermind.desk import Desk

    while not stop.is_set():
        try:
            with Desk(path) as d:
                d.monitor.poll(due_only=True)
                if not stop.is_set():
                    d.tick()
        except (sqlite3.Error, OSError, ValueError) as exc:
            print(f"本轮调度未完成，稍后重试（{type(exc).__name__}）", file=sys.stderr)
        stop.wait(30)


def serve(path: Path, port: int = 8765, *, watch: bool = False) -> None:
    """只允许以指定数字回环地址打开。Ctrl+C 关闭。"""
    with _Server(path, port) as server:
        stop = Event()
        if watch:
            print("已开启到期订阅与作业检查，退出本机服务时停止。", flush=True)
            worker = Thread(target=_watch, args=(path, stop), daemon=True)
            worker.start()
        print(f"EverMind 已启动，请打开 http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
            if watch:
                worker.join(timeout=3)

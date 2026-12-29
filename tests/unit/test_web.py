"""在数字回环地址上通过真实 HTTP 验证隔离、交互和本地数据流。"""

import http.client
import json
import re
from datetime import date
from threading import Event, Thread

import pytest

from evermind.desk import Desk
from evermind.interfaces.web import _Server, _watch


@pytest.fixture
def local(tmp_path):
    path = tmp_path / "web.db"
    with _Server(path, 0) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield server.server_port, path
        finally:
            server.shutdown()
            thread.join(2)
            assert not thread.is_alive()


def _req(port, method, path, params=None, headers=None):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=25)
    try:
        body = None if params is None else json.dumps(params, ensure_ascii=False).encode()
        client.request(method, path, body=body, headers=headers or {})
        response = client.getresponse()
        return response.status, response.headers, response.read().decode()
    finally:
        client.close()


def _headers(port):
    code, headers, page = _req(port, "GET", "/")
    assert code == 200 and "EverMind" in page and "资料库" in page
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Cache-Control"] == "no-store"
    token = re.search(r'name="evermind" content="([^"]+)"', page)[1]
    return {
        "Origin": f"http://127.0.0.1:{port}",
        "X-EverMind": token,
        "Content-Type": "application/json",
    }


@pytest.fixture
def api(local):
    port, _ = local
    headers = _headers(port)

    def call(op, **data):
        code, _, raw = _req(port, "POST", "/api", {"action": op, **data}, headers)
        assert code == 200, raw
        return json.loads(raw)["data"]

    return call


def test_script_and_origin_controls(local):
    port, path = local
    headers = _headers(port)
    for asset in ("/app.css", "/app.js", "/brand.svg", "/landscape.svg"):
        code, _, source = _req(port, "GET", asset)
        assert code == 200 and source.strip()
        assert not any(op in source for op in ("innerHTML", "document.write", "eval("))
    assert _req(port, "GET", "/../.env")[0] == 404
    assert _req(port, "GET", "/", headers={"Host": "example.org"})[0] == 403
    assert _req(port, "GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    for override in (
        {"Origin": "null"},
        {"Origin": "http://localhost"},
        {"Host": "example.org"},
        {"X-EverMind": "invalid"},
        {"Sec-Fetch-Site": "cross-site"},
    ):
        assert _req(port, "POST", "/api", {}, headers | override)[0] == 403
    assert _req(port, "POST", "/api", {}, headers | {"Content-Type": "text/plain"})[0] == 415
    assert _req(port, "POST", "/api", {"value": "a" * 33000}, headers)[0] == 413
    assert not path.exists()


def test_no_web_ingestion_or_live_fetch(local):
    port, _ = local
    headers = _headers(port)
    for op in ("import", "poll", "subscribe", "serve", "bash", "../../.env"):
        code, _, raw = _req(port, "POST", "/api", {"action": op}, headers)
        assert code == 400 and "未知操作" in raw
    assert (
        _req(port, "POST", "/api", {"action": "reference", "ref": "../.env"}, headers)[2]
        == '{"data": null}'
    )


def test_web_advice_review_and_explicit_opt_in(local, api, tmp_path):
    port, path = local
    feed = tmp_path / "news.json"
    feed.write_text(
        json.dumps(
            [dict(id="a", title="Agent breaking change"), dict(id="b", title="Agent 小修订")]
        ),
        encoding="utf8",
    )
    with Desk(path) as d:
        d.monitor.subscribe(str(feed), "技术", keywords="Agent")
        d.monitor.poll()
    data = api("attention")
    assert data["stats"]["mode"] == "shadow"
    for item in data["samples"]:
        api("label_attention", id=item["id"], expected=item["advice"])
    h = _headers(port)
    for opt in [False, "true", 1]:
        assert (
            _req(
                port, "POST", "/api", dict(action="set_attention", mode="apply", confirmed=opt), h
            )[0]
            == 400
        )
    assert api("set_attention", mode="apply", confirmed=True)["mode"] == "apply"
    assert api("set_attention", mode="shadow", confirmed=True)["mode"] == "shadow"


def test_web_approves_only_evaluated_experience(local, api, tmp_path):
    port, path = local

    def put(name, content):
        f = tmp_path / (name + ".md")
        f.write_text(content, encoding="utf8")
        with Desk(path) as d:
            sid = d.kb.import_path(f)[0]["source_id"]
            return d.kb.search("", source=sid)[0]["ref"]

    proof = put("train", "分层导航小世界图是一种图索引。")
    a = api("ask", question="HNSW", mode="auto")
    b = api("ask", question="分层导航小世界图", mode="auto")
    item = api("propose_experience", miss=a["id"], fix=b["id"], proof=proof)
    h = _headers(port)
    data = dict(action="change_experience", operation="enable", id=item["id"])
    assert _req(port, "POST", "/api", data | dict(confirmed=True), h)[0] == 400
    pos = put("positive", "分层导航小世界图使用多层图结构。")
    neg = put("negative", "检索时还可以用倒排表。")
    assert api("test_experience", id=item["id"], positive=pos, negative=neg)["passed"]
    assert _req(port, "POST", "/api", data | dict(confirmed="yes"), h)[0] == 400
    assert not api("experiences")[0]["active"]
    api("change_experience", operation="enable", id=item["id"], confirmed=True)
    assert api("ask", question="HNSW", mode="auto")["experience"] == item["id"]


def test_web_preference_only_allows_built_in_fields(local, api):
    port, _ = local
    h = _headers(port)
    for op in ("preference", "compare_preference"):
        assert (
            _req(port, "POST", "/api", dict(action=op, key="private", value="forbidden"), h)[0]
            == 400
        )
    api("preference", key="role", value="Agent", effective="2023-12-18", until="2023-12-20")
    p = api("compare_preference", key="role", day="2023-12-19")
    assert not p["then"] and p["revised"]["value"] == "Agent"
    assert "Agent" not in api("review", day="2023-12-19")["report"]
    assert "修订后 Agent" in api("review", day="2023-12-19", corrected=True)["report"]


def test_knowledge_references_and_private_trace(local, api, tmp_path):
    _, path = local
    note = tmp_path / "agent.md"
    note.write_text("# Agent\n\nAgent 检索支持引用与索引，工具调用必须校验参数。", encoding="utf-8")
    with Desk(path) as d:
        d.kb.import_path(note)
    view = api("overview")
    doc_id = view["sources"][0]["source_id"]
    answer = api("ask", question="Agent 检索", source=doc_id)
    assert answer["simulation"] and answer["team"] and answer["status"] == "completed"
    assert api("trace", run=answer["id"])[0]["node"] == "plan"
    ref = answer["citations"][0]["ref"]
    assert api("reference", ref=ref)["source_id"] == doc_id
    assert ref in {row["ref"] for row in api("library", source=doc_id, query="Agent")}
    assert api("overview")["history"][0]["id"] == answer["id"]
    with Desk(path) as d:
        d.kb.remove(doc_id)
    assert api("reference", ref=ref) is None
    assert not api("overview")["history"][0]["citations"]


def test_web_practice_and_review(local, api, tmp_path):
    _, path = local
    note = tmp_path / "lesson.md"
    note.write_text("# Agent\n\nAgent 检索并引用证据，调用工具前校验权限。", encoding="utf-8")
    with Desk(path) as d:
        d.kb.import_path(note)
    item = api("start", topic="Agent", role="开发", project="学习")
    score = api("answer", id=item["id"], answer="检索后引用")
    assert score["id"] == item["id"]
    assert api("result", id=item["id"])["score"] == score["score"]
    assert api("retake", id=item["id"])["retake"] == item["id"]
    assert api("followup", id=item["id"])["followup"] == item["id"]
    assert len(api("practice")) == 3
    day = date.today().isoformat()
    api("record", day=day, action_text="离线测试", result="未通过", status="fail")
    review = api("review", day=day)
    assert "未通过" in review["report"] and "本地面试评分" in review["report"]


def test_projects_and_inbox(local, api, tmp_path):
    _, path = local
    name = "测试 <script>"
    api("create", name=name, goal="实施项目")
    task = api("task", name=name, title="学习")
    api("update", id=task["id"], status="blocked", note="需授权")
    api("decision", name=name, content="等授权")
    assert api("projects")[0]["blocked"] == 1
    assert api("project", name=name)["decisions"][0]["content"] == "等授权"
    feed = tmp_path / "public.json"
    feed.write_text('[{"title":"Agent 新论文"}]', encoding="utf-8")
    with Desk(path) as d:
        d.monitor.set_quiet(0, 0)
        d.monitor.subscribe(str(feed), "论文", keywords="Agent")
        d.monitor.poll()
    assert api("overview")["unread"] == 1
    alert = api("inbox")["alerts"][0]
    assert api("unread") == {"count": 1, "latest": alert["alert_id"]}
    assert api("read", alert_id=alert["alert_id"])
    assert api("overview")["unread"] == 0
    assert api("unread") == {"count": 0, "latest": None}


def test_host_opt_in_watcher_processes_due_work_and_stops(tmp_path, monkeypatch):
    path = tmp_path / "watched.db"
    feed = tmp_path / "news.json"
    feed.write_text('[{"title":"RAG 新论文"}]', encoding="utf8")
    with Desk(path) as d:
        d.monitor.set_quiet(0, 0)
        d.monitor.subscribe(str(feed), "论文", keywords="RAG")
        d.scheduler.schedule("review", 0)
    done = Event()
    tick = Desk.tick

    def once(d):
        result = tick(d)
        done.set()
        return result

    monkeypatch.setattr(Desk, "tick", once)
    worker = Thread(target=_watch, args=(path, done), daemon=True)
    worker.start()
    worker.join(timeout=10)
    assert done.is_set() and not worker.is_alive()
    with Desk(path) as d:
        assert len(d.monitor.inbox()) == 1
        assert d.scheduler.jobs()[0]["status"] == "completed"


def test_web_clarification_must_belong_to_waiting_web_run(local, api, tmp_path):
    port, path = local
    for name, num in [("青松", 63), ("白露", 72)]:
        (tmp_path / (name + ".md")).write_text(
            f"{name}项目实测 P95 延迟 {num}ms。", encoding="utf-8"
        )
    with Desk(path) as d:
        for file in tmp_path.glob("*.md"):
            d.kb.import_path(file)
    ask = api("ask", question="P95 延迟实测是多少？", mode="auto")
    assert ask["stage"] == "clarify" and "青松" in ask["clarification"]["options"]
    h = _headers(port)
    for extra in [dict(clarify="其他"), dict(decline=1), dict(clarify="白露", decline=True)]:
        assert (
            _req(port, "POST", "/api", dict(action="resolve", run=ask["id"], **extra), h)[0] == 400
        )
    answer = api("resolve", run=ask["id"], clarify="青松")
    assert answer["status"] == "completed" and "63ms" in answer["answer"]
    assert "72ms" not in answer["answer"]
    assert (
        _req(port, "POST", "/api", dict(action="resolve", run=ask["id"], decline=True), h)[0] == 400
    )
    with Desk(path) as d:
        import asyncio

        other = asyncio.run(d.assistant.ask("P95 延迟实测是多少？", session="cli"))
    assert (
        _req(port, "POST", "/api", dict(action="resolve", run=other["id"], decline=True), h)[0]
        == 400
    )

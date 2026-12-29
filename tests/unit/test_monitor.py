"""订阅端到端只使用合成文件与假网络。"""

import json
from datetime import datetime
from unittest.mock import MagicMock

import pytest

from evermind.applications import daily_research
from evermind.applications.daily_research import Monitor, sources
from evermind.storage import connect


@pytest.fixture
def monitor(tmp_path):
    db = connect(tmp_path / "public.db")
    try:
        yield Monitor(db)
    finally:
        db.close()


def _feed(path, *, summary="掌握 Agent", url="https://example.org/job?id=1"):
    path.write_text(
        json.dumps(
            {
                "items": [
                    {"id": "1", "title": "开发工程师", "summary": summary, "url": url},
                    {"title": "系统维护公告", "date": "2026-12-29"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def test_subscribe_poll_replay_mutation_quiet_hours_and_removal(monitor, tmp_path):
    p = tmp_path / "jobs.json"
    feed = _feed(p)
    a = monitor.subscribe(feed, "岗位", keywords="开发,检索")
    assert a == monitor.subscribe(feed, "岗位", keywords="开发,检索")
    assert len(monitor.subscriptions()) == 1
    t = datetime(2026, 12, 29, 23)
    assert monitor.poll(now=t) == [dict(source_id=a, new=2, updated=0, alerts=1, error="")]
    assert monitor.poll(due_only=True, now=t) == []
    assert monitor.poll(now=t)[0]["new"] == 0
    assert monitor.inbox(now=datetime(2026, 12, 30, 7, 59)) == []
    alerts = monitor.inbox(now=datetime(2026, 12, 30, 8))
    assert len(alerts) == 1 and "开发" in alerts[0]["reason"]
    assert alerts[0]["locator"] == "https://example.org/job?id=1"
    ref = alerts[0]["ref"]
    assert monitor.get(ref) == monitor.search("Agent")[0]
    assert monitor.mark_read(alerts[0]["alert_id"])
    assert monitor.inbox(unread_only=True, now=datetime(2026, 12, 30, 9)) == []
    assert "系统维护" in monitor.report("2026-12-29")
    assert "没有记录" in monitor.report("2026-12-30")
    _feed(p, summary="要求检索经验")
    now = datetime(2026, 12, 30, 12)
    result = monitor.poll(a, now=now)[0]
    assert result["updated"] == result["alerts"] == 1
    assert len(monitor.search("开发")) == 1 and not monitor.search("Agent")
    assert monitor.get(ref)["summary"] == "掌握 Agent"
    assert "更新" in monitor.report("2026-12-30")
    assert len(monitor.inbox(unread_only=True, now=now)) == 1
    assert monitor.unsubscribe(a)
    assert not monitor.inbox(now=now) and not monitor.search("开发")
    assert monitor.get(ref) is None


def test_duplicates_from_multiple_sources_share_one_alert(monitor, tmp_path):
    monitor.set_quiet(0, 0)
    ids = []
    for n in range(2):
        feed = _feed(tmp_path / f"{n}.json", url=f"https://example.org/p?utm_source={n}")
        ids.append(monitor.subscribe(feed, "岗位", keywords="Agent"))
    now = datetime(2026, 12, 29, 23)
    assert sum(r["alerts"] for r in monitor.poll(now=now)) == 1
    assert monitor.report("2026-12-29").count("开发工程师") == 1
    assert len(monitor.inbox(now=now)) == 1
    assert monitor.unsubscribe(ids[0])
    assert monitor.inbox(now=now)[0]["source_id"] == ids[1]


def test_no_partial_commit_when_alert_fails(monitor, tmp_path):
    monitor.subscribe(_feed(tmp_path / "jobs.json"), "岗位", keywords="agent")
    monitor.db.execute("""
        CREATE TRIGGER fail BEFORE INSERT ON feed_alerts
        BEGIN SELECT RAISE(ABORT,'simulate crash'); END;
    """)
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        monitor.poll()
    assert not monitor.search("Agent")
    monitor.db.execute("DROP TRIGGER fail")
    assert monitor.poll()[0]["alerts"] == 1


def test_rss_and_atom_and_isolate_malformed_entries(monitor, tmp_path):
    paths = [tmp_path / name for name in ("s.rss", "s.atom", "bad.xml", "bad.json")]
    paths[0].write_text("""<rss><channel><item><title>v2.0</title>
       <description><![CDATA[<p>breaking change</p>]]></description>
       <link>https://example.org/project</link></item></channel></rss>""")
    paths[1].write_text("""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><title>New paper</title><link rel="alternate" href="https://example.org/p"/>
      <summary>Agent memory</summary></entry></feed>""")
    paths[2].write_text("<!DOCTYPE foo><rss/>")
    paths[3].write_text('[{"title":"should not be imported"},42]')
    for p, category in zip(paths, ["开源", "论文", "开源", "论文"], strict=True):
        monitor.subscribe(str(p), category)
    outcomes = monitor.poll()
    assert [r["new"] for r in outcomes] == [1, 1, 0, 0]
    assert outcomes[0]["alerts"] == 1
    assert monitor.search("paper")[0]["url"] == "https://example.org/p"
    assert monitor.search("breaking")[0]["summary"] == "breaking change"
    assert outcomes[2]["error"] and outcomes[3]["error"]
    assert not monitor.search("should")


@pytest.mark.parametrize(
    "invalid",
    [
        "http://example.org",
        "https://127.0.0.1",
        "https://localhost",
        "file:///data",
        "https://[::1]/",
        "https://10.0.0.1",
        "https://x@example.org",
        "https://example.org:8443",
        "https://[::ffff:127.0.0.1]/",
        "https://169.254.169.254/",
    ],
)
def test_reject_invalid_sources(monitor, invalid):
    with pytest.raises(sources.SourceError):
        monitor.subscribe(invalid, "技术")


def test_dns_checked_before_any_request_and_pin_validated_address(monitor, monkeypatch):
    sid = monitor.subscribe("https://example.org/feed?token=secret", "技术")
    addresses = [(2, 1, 0, "", ("8.8.8.8", 443)), (2, 1, 0, "", ("192.168.1.1", 443))]
    request = MagicMock(return_value=b"[]")
    monkeypatch.setattr(sources.socket, "getaddrinfo", lambda *a, **kw: addresses)
    monkeypatch.setattr(sources, "_request", request)
    assert monitor.poll(sid)[0]["error"]
    assert "secret" not in repr(monitor.subscriptions())
    request.assert_not_called()
    addresses.pop()
    assert not monitor.poll(sid)[0]["error"]
    request.assert_called_once_with("example.org", "/feed?token=secret", 2, ("8.8.8.8", 443))


@pytest.mark.parametrize("status,length", [(302, 0), (200, sources.MAX_BYTES + 1), (200, 15)])
def test_forbid_redirects_oversize_or_incomplete(monkeypatch, status, length):
    fake_socket, context, conn = MagicMock(), MagicMock(), MagicMock()
    response = conn.getresponse.return_value.__enter__.return_value
    response.status = status
    response.length = length
    response.read1.return_value = b""
    response.getheader.return_value = "identity"
    monkeypatch.setattr(sources.socket, "socket", lambda *a: fake_socket)
    monkeypatch.setattr(sources.ssl, "create_default_context", lambda: context)
    monkeypatch.setattr(sources.http.client, "HTTPSConnection", lambda *a, **kw: conn)
    with pytest.raises(sources.SourceError):
        sources._request("example.org", "/feed", 2, ("8.8.8.8", 443))
    context.wrap_socket.assert_called_once_with(
        fake_socket.__enter__.return_value, server_hostname="example.org"
    )
    conn.request.assert_called_once()
    assert response.read1.call_count == int(length == 15)


def test_source_control_characters_cannot_reach_local_evidence(monitor, tmp_path):
    entry = _feed(tmp_path / "test.json", summary="Agent \ud800 \u001b \u202e 资料")
    monitor.subscribe(entry, "技术", keywords="Agent")
    assert not monitor.poll()[0]["error"]
    assert monitor.search("Agent")[0]["summary"] == "Agent 资料"


def test_revocation_during_request_discards_content(monitor, tmp_path, monkeypatch):
    p = tmp_path / "job.json"
    sid = monitor.subscribe(_feed(p), "岗位")

    def cancelled(_):
        monitor.unsubscribe(sid)
        return p.read_bytes()

    monkeypatch.setattr(daily_research, "read_source", cancelled)
    assert monitor.poll()[0]["error"]
    assert monitor.search("掌握") == []

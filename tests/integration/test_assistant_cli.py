"""Exercise the public CLI across independent invocations, using only temporary inputs."""

import json

import pytest
from typer.testing import CliRunner

from evermind.__main__ import app


@pytest.fixture
def cli(tmp_path):
    runner = CliRunner()
    root = ["--db", str(tmp_path / "assistant.sqlite3"), "--json"]

    def invoke(*args, deny=False):
        result = runner.invoke(app, [*root, *map(str, args)], input="n\n" if deny else None)
        if deny:
            assert result.exit_code != 0 and isinstance(result.exception, SystemExit), result
            return result.output
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.stdout)

    return invoke


def test_opt_in_import_resume_and_revoke(cli, tmp_path):
    folder = tmp_path / "学习笔记"
    folder.mkdir()
    note = folder / "重试.md"
    note.write_text("SDK.max_retries=0", encoding="utf8")
    cli("library", "add", folder, deny=True)
    assert not cli("library", "list")
    (source,) = cli("library", "add", folder, "--yes")
    run = cli("ask", "SDK", "--source", source["source_id"], "--pause-after", "collect")
    assert run["simulation"] and run["status"] == "paused"
    answer = cli("resume", run["id"])
    assert answer["status"] == "completed"
    ref = answer["citations"][0]["ref"]
    assert cli("cite", ref)["text"] == "SDK.max_retries=0"
    assert [step["node"] for step in cli("trace", run["id"])].count("collect") == 1
    assert cli("library", "remove", source["source_id"], "--yes")["removed"]
    assert note.is_file() and not cli("search", "SDK")
    assert "失效" in cli("cite", ref, deny=True)


def test_demo_uses_its_own_database(cli):
    demo = cli("demo")
    assert demo["resumed"] and {"bm25", "vector", "reviewer"} <= set(demo["roles"])
    assert demo["alerts"] and all(demo["research"].values())
    assert demo["scores"][1] > demo["scores"][0]
    tour = demo["upgrade"]
    assert tour["pending"] == "clarify" and "63 毫秒" in tour["clarified"]["quote"]
    assert tour["comparison"]["strategy"] == "independent_projects"
    assert "P99" in tour["missing_items"][0] and len(tour["comparison"]["quotes"]) == 2
    assert tour["experience"]["before"] == "unknown" and tour["experience"]["after"] == "extractive"
    assert tour["memory"]["then"] is None and tour["memory"]["today"] == "向量检索"
    assert set(tour["reminders"]["actions"]) == {"now", "digest", "quiet"}
    assert tour["reminders"]["mode"] == "shadow"
    assert not cli("library", "list") and not cli("runs")


def test_local_feed_polled_once_and_alert_acknowledged(cli, tmp_path):
    path = tmp_path / "news.json"
    path.write_text(
        json.dumps([dict(id="one", title="SDK 更新", url="https://example.org/sdk")]),
        encoding="utf8",
    )
    cli("feed", "quiet", "0", "0")
    sub = cli("feed", "add", path, "技术", "--keywords", "SDK", "--yes")
    job = cli("jobs", "add", "poll", "0")
    (result,) = cli("tick")
    assert result["job_id"] == job["job_id"] and result["status"] == "completed"
    assert not cli("tick")
    (alert,) = cli("inbox", "--unread")
    assert alert["source_id"] == sub["source_id"] and alert["title"] == "SDK 更新"
    assert cli("inbox", "--read", alert["alert_id"])["read"]
    assert not cli("inbox", "--unread")


def test_local_integer_function_and_external_authorization(cli, tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("未获授权，禁止调用远端或打开 MCP")

    monkeypatch.setattr("evermind.sandbox.run_remote", unexpected)
    monkeypatch.setattr("evermind.interfaces.mcp.build_server", unexpected)
    program = tmp_path / "double.wat"
    program.write_text(
        '(module (func (export "run") (param i32) (result i32) local.get 0 i32.const 2 i32.mul))',
        encoding="utf8",
    )
    assert cli("sandbox", program, "21") == [42]
    assert "--yes" in cli("sandbox", program, "21", "--remote", deny=True)
    assert "--yes" in cli("mcp", "unapproved", deny=True)


def test_cli_clarification_and_budget(cli, tmp_path):
    for name, num in [("青松", 63), ("白露", 72)]:
        note = tmp_path / (name + ".md")
        note.write_text(f"{name}项目实测 P95 延迟 {num}ms。", encoding="utf-8")
        cli("library", "add", note, "--yes")
    row = cli("ask", "P95 延迟实测是多少？", "--tool-budget", "2")
    assert row["stage"] == "clarify" and row["reserved"] == 2
    assert cli("resume", row["id"], "--clarify", "白露")["quality"] == "extractive"
    again = cli("ask", "P95 延迟实测是多少？", "--mode", "team")
    assert cli("resume", again["id"], "--decline")["stop_reason"] == "declined"


def test_cli_memory_time_axes(cli):
    value = cli(
        "memory",
        "set",
        "role",
        "Agent",
        "--effective",
        "2023-01-02",
        "--until",
        "2023-01-05",
        "--reason",
        "摘自计划",
    )
    assert value["version"] == 1 and value["reason"] == "摘自计划"
    assert cli("memory", "get", "role", "--valid-on", "2023-01-04") == "Agent"
    assert cli("memory", "get", "role", "--valid-on", "2023-01-05") == ""
    assert not cli("memory", "get", "role", "--valid-on", "2023-01-03", "--known-on", "2023-01-03")
    assert cli("memory", "compare", "role", "2023-01-03")["changed"]
    assert "修订后 Agent" in cli("review", "2023-01-03", "--corrected")
    assert not cli("memory", "list")


def test_cli_proposal_and_explicit_activation(cli, tmp_path):
    def put(name, content):
        file = tmp_path / (name + ".md")
        file.write_text(content, encoding="utf8")
        (item,) = cli("library", "add", file, "--yes")
        return item["source_id"]

    put("train", "分层导航小世界图是一种图索引。")
    a = cli("ask", "HNSW")
    b = cli("ask", "分层导航小世界图")
    p = cli("experience", "propose", a["id"], b["id"], b["citations"][0]["ref"])
    put("positive", "分层导航小世界图在向量近邻检索中很常见。")
    put("negative", "倒排索引由倒排表构成。")
    pos = cli("search", "向量近邻")[0]["ref"]
    neg = cli("search", "倒排索引")[0]["ref"]
    assert cli("experience", "evaluate", p["id"], pos, neg)["passed"]
    cli("experience", "change", p["id"], "enable", deny=True)
    assert not cli("experience", "list")[0]["active"]
    cli("experience", "change", p["id"], "enable", "--yes")
    assert cli("ask", "HNSW")["experience"] == p["id"]
    assert cli("experience", "history")[-1]["action"] == "enable"
    cli("experience", "change", p["id"], "disable", "--yes")
    assert cli("ask", "HNSW")["quality"] == "unknown"


def test_cli_opt_in_notification_policy(cli, tmp_path):
    feed = tmp_path / "research.json"
    feed.write_text(
        json.dumps(
            [dict(id="a", title="Agent breaking change"), dict(id="b", title="Agent 小修订")]
        ),
        encoding="utf8",
    )
    cli("feed", "add", feed, "技术", "--keywords", "Agent", "--yes")
    assert cli("feed", "poll")[0]["alerts"] == 2
    data = cli("feed", "audit")
    assert data["stats"]["mode"] == "shadow"
    for item in data["samples"]:
        cli("feed", "label", item["id"], item["advice"])
    assert cli("feed", "policy")["eligible"]
    assert "确认将后续" in cli("feed", "policy", "apply", deny=True)
    assert cli("feed", "policy", "apply", "--yes")["mode"] == "apply"
    assert cli("feed", "policy", "shadow", "--yes")["mode"] == "shadow"

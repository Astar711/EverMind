"""跨 CLI 调用检查学习反馈链。"""

import json

import pytest
from typer.testing import CliRunner

from evermind.__main__ import app


@pytest.fixture
def cli(tmp_path):
    runner = CliRunner()

    def invoke(*args, error=False, answer=""):
        result = runner.invoke(
            app, ["--db", str(tmp_path / "learner.db"), "--json", *args], input=answer
        )
        if error:
            assert result.exit_code != 0
            return result.output
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.output)

    return invoke


def test_local_note_to_interview_and_review(cli, tmp_path):
    file = tmp_path / "demo.txt"
    file.write_text("RAG 的步骤包括切分、向量检索、重排、引用。", encoding="utf-8")
    sid = cli("library", "add", str(file))[0]["source_id"]
    cli("memory", "set", "role", "检索工程师")
    assert cli("memory", "get", "role") == "检索工程师"
    [change] = cli("memory", "history", "role")
    assert cli("memory", "history", "role", "--day", change["day"]) == [change]
    cli("memory", "history", "--day", "not-a-date", error=True)
    cli("memory", "set", "detail", "brief")
    cli("memory", "rollback", "detail", "0", "--yes")
    assert len(cli("memory", "list")) == 1
    q = cli("interview", "start", "RAG", "--project", "测试项目")
    assert "检索工程师" in q["question"]
    first = str(q["id"])
    grade = cli("interview", "answer", first, "切分、检索")
    assert 0 < grade["score"] < 100
    assert cli("interview", "show", first)["matched"] == grade["matched"]
    follow = cli("interview", "followup", first)
    assert follow["question"] == grade["follow_up"]
    cli("interview", "answer", str(follow["id"]), "向量、重排、引用")
    second = cli("interview", "retake", first)
    result = cli("interview", "answer", str(second["id"]), "切分、向量检索、重排、引用")
    assert result["score"] == 100 and result["delta"] > 0
    assert len(cli("interview", "history")) == 3
    cli("record", "pytest", "1 passed", "--status", "pass", "--evidence", q["ref"])
    report = cli("review")
    assert "自报验证通过" in report and "本地面试评分" in report
    assert cli("review", "--events")
    cli("library", "remove", sid, "--yes")
    assert cli("interview", "history") == []
    assert "没有可用" in cli("review")


def test_projects_cli_and_policy_consent(cli):
    cli("project", "create", "A", "首次目标")
    cli("project", "revise", "A", "新目标")
    task = str(cli("project", "add", "A", "整理笔记", "--due", "2026-12-29")["id"])
    cli("project", "update", task, "blocked", "--note", "缺资料")
    cli("project", "decide", "A", "按优先级安排")
    assert cli("project", "show", "A")["goal"] == "新目标"
    assert cli("project", "list")[0]["blocked"] == 1
    assert cli("project", "reminders", "2026-12-25")[0]["note"] == "缺资料"
    cli("project", "update", task, "done")
    assert cli("project", "reminders") == []
    cli("adapt", "feedback", "RAG", error=True)
    for _ in range(2):
        cli("adapt", "feedback", "RAG", "--useful")
        cli("adapt", "feedback", "SDK", "--not-useful")
    candidate = str(cli("adapt", "propose")["id"])
    cli("adapt", "apply", candidate, error=True, answer="n\n")
    assert cli("adapt", "current")["topic"] == ""
    cli("adapt", "apply", candidate, "--yes")
    assert cli("adapt", "current")["topic"] == "RAG"
    assert len(cli("adapt", "history")["feedback"]) == 4
    cli("adapt", "rollback", "--yes")
    assert cli("adapt", "current")["topic"] == ""


def test_indexed_evermind_session_not_counted_twice(cli, tmp_path):
    path = tmp_path / "evidence.md"
    path.write_text("RAG 的基础流程是检索与生成。", encoding="utf-8")
    cli("library", "add", str(path))
    for _ in range(2):
        cli("ask", "RAG", "--session", "test")
    cli("session", "index", "test", "--yes")
    events = cli("review", "--events")
    assert [row["category"] for row in events].count("本人讨论") == 2
    assert [row["category"] for row in events].count("AI 解释") == 2

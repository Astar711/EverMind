"""对照真实本地知识导入，覆盖角色边界、评分隔离和来源撤销。"""

from contextlib import closing
from datetime import date

import pytest

from evermind.applications.interview import Interview
from evermind.applications.learning_review import LearningReview
from evermind.knowledge import Knowledge
from evermind.memory import Memory
from evermind.storage import connect

DAY = "2026-12-15"
ITEM = "EverMind 中的 RAG 包括向量检索、重排和引用。"


@pytest.fixture
def library(tmp_path):
    with closing(connect(tmp_path / "study.db")) as db:
        kb = Knowledge(db)
        file = tmp_path / "agent.md"
        file.write_text(ITEM, encoding="utf-8")
        kb.import_path(file, day=DAY)
        yield kb, file


def test_report_groups_and_links_evidence_without_confusing_actions_and_claims(library):
    kb, _ = library
    kb.import_chat(
        "chat",
        [
            {"role": "assistant", "content": "说完成测试并不表示真的执行过。"},
            {"role": "user", "content": "我如何核对？"},
        ],
        day=DAY,
    )

    class Sessions:
        def on_day(self, day):
            return [
                {
                    "day": DAY,
                    "kind": "chat",
                    "role": "assistant",
                    "ref": "a",
                    "text": "![不可加载](https://example.test/x)",
                    "source": "会话",
                    "locator": "2",
                }
            ] * 2

    summary = LearningReview(kb, Sessions(), kb.db)
    ref = kb.search("RAG")[0]["ref"]
    action = summary.record(DAY, "pytest -q", "有失败", status="fail", evidence=ref)
    rows = summary.events(DAY)
    assert [r["ref"] for r in rows].count("a") == 1
    report = summary.report(DAY)
    for label in ["学习笔记", "AI 解释", "本人讨论", "自报验证失败", action["ref"], ref]:
        assert label in report
    assert "复查失败原因" in report
    assert "![不可加载]" not in report
    assert "没有可用" in summary.report("2026-12-16")
    with pytest.raises(ValueError):
        summary.record(DAY, "untrusted", "pass", evidence="invalid")
    with pytest.raises(ValueError):
        summary.record(DAY, "cmd", "info", status="verified")
    with pytest.raises(ValueError):
        summary.report("2026-12-32")


def test_interview_with_feedback_retest_and_weakness_fairness(library):
    kb, _ = library
    session = Interview(kb.db, kb)
    memory = Memory(kb.db)
    memory.set("role", "检索工程师")
    item = session.start("RAG")
    assert "检索工程师" in item["question"] and "重排" not in item["question"]
    assert "如何检查依据" in item["question"]
    assert "answer" not in item
    with pytest.raises(ValueError):
        session.followup(item["id"])
    first = session.answer(item["id"], "向量检索")
    assert 0 < first["score"] < 100
    assert "重排" in first["missing"] and first["missing"][0] in first["follow_up"]
    assert first["evidence"] == ITEM
    assert session.answer(item["id"], "向量检索") == first
    with pytest.raises(ValueError):
        session.answer(item["id"], "覆盖旧答案")
    follow = session.followup(item["id"])
    assert session.followup(item["id"])["id"] == follow["id"]
    extra = session.answer(follow["id"], "还需重排和引用")
    assert extra["score"] == 100 and extra["basis"] == "追问与原答合计"
    assert session.start()["selection"] == "薄弱项"
    memory.set("role", "新岗位")
    retake = session.start(retake=item["id"])
    assert retake["question"] == item["question"]
    final = session.answer(retake["id"], ITEM)
    assert final["score"] == 100 and final["delta"] == 100 - first["score"]
    assert session.review(retake["id"])["previous_score"] == first["score"]
    today = LearningReview(kb).report(date.today().isoformat())
    assert "本地面试评分" in today and item["ref"] in today
    with pytest.raises(ValueError):
        session.start("新题", retake=item["id"])


def test_learning_derivatives_are_removed_on_source_update_and_revocation(library):
    kb, file = library
    session = Interview(kb.db, kb)
    summary = LearningReview(kb)
    first = session.start("RAG")
    session.answer(first["id"], ITEM)
    session.followup(first["id"])
    session.start(retake=first["id"])
    summary.record(DAY, "test", "answer", evidence=first["ref"])
    file.write_text("MCP 是工具协议。", encoding="utf-8")
    kb.import_path(file, day=DAY)
    assert session.history() == []
    assert "本人登记" not in summary.report(DAY)
    with pytest.raises(ValueError):
        session.review(first["id"])
    q = session.start("MCP")
    kb.remove(kb.get(q["ref"])["source_id"])
    with pytest.raises(ValueError):
        session.answer(q["id"], "MCP")


def test_chat_never_becomes_reference_and_conflicts_block_grading(library, tmp_path):
    kb, _ = library
    session = Interview(kb.db, kb)
    kb.import_chat("old", [{"role": "user", "content": "PretendFact 可靠"}], day=DAY)
    with pytest.raises(ValueError):
        session.start("PretendFact")
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("AgentClient.max_retries=0", encoding="utf-8")
    b.write_text("AgentClient.max_retries=3", encoding="utf-8")
    kb.import_path(a, day=DAY)
    q = session.start("AgentClient")
    kb.import_path(b, day=DAY)
    with pytest.raises(ValueError, match="冲突"):
        session.answer(q["id"], "默认不重试")
    with pytest.raises(ValueError):
        session.start("AgentClient")
    assert session.history()[0]["conflict"]


def test_approved_strategy_changes_selection_not_scoring(library, tmp_path):
    kb, _ = library
    it = Interview(kb.db, kb)
    path = tmp_path / "mcp.md"
    path.write_text("MCP 负责工具声明与权限验证", encoding="utf-8")
    kb.import_path(path, day=DAY)
    for _ in range(2):
        it.adaptive.feedback("MCP", True)
        it.adaptive.feedback("RAG", False)
    proposal = it.adaptive.propose()
    it.adaptive.apply(proposal["id"], confirmed=True)
    item = it.start()
    assert item["topic"] == "MCP" and item["selection"] == "批准策略"
    assert it.start("RAG")["selection"] == "指定"
    it.memory.set("focus", "RAG")
    assert it.start()["selection"] == "偏好"
    it.memory.rollback("focus", 0)
    it.adaptive.rollback()
    assert it.start()["selection"] == "可用资料"


def test_retry_setting_matches_the_count_not_just_the_field_name(library):
    kb, path = library
    it = Interview(kb.db, kb)
    path.write_text("SDK.max_retries=3", encoding="utf-8")
    kb.import_path(path, day=DAY)
    question = it.start("SDK")
    wrong = it.answer(question["id"], "SDK.max_retries=30")
    assert wrong["score"] == 0 and wrong["missing"] == ["max_retries=3"]
    another = it.start(retake=question["id"])
    assert it.answer(another["id"], "重试 3 次")["score"] == 100
    path.write_text("SDK.max_retries=0", encoding="utf-8")
    kb.import_path(path, day=DAY)
    assert it.answer(it.start("SDK")["id"], "不重试")["score"] == 100


def test_registered_project_and_role_shape_question_but_never_grade(library, tmp_path):
    kb, _ = library
    file = tmp_path / "mcp.md"
    file.write_text("MCP 负责工具声明与权限校验。", encoding="utf-8")
    kb.import_path(file, day=DAY)
    it = Interview(kb.db, kb)
    it.memory.set("role", "检索工程师")
    it.memory.set("project", "练习项目")
    it.projects.create("练习项目", "落地 MCP")
    task = it.projects.add("练习项目", "准备联调")
    it.projects.update(task["id"], "blocked", "私密备注")
    exam = it.start()
    assert exam["selection"] == "项目目标" and kb.get(exam["ref"])["title"] == file.name
    assert "落地 MCP" in exam["question"] and "准备联调" in exam["question"]
    assert "私密备注" not in exam["question"]
    assert "衡量检索质量" in exam["question"]
    assert it.answer(exam["id"], "准备联调")["score"] == 0
    it.projects.revise("练习项目", "新目标")
    it.projects.update(task["id"], "done")
    assert it.start(retake=exam["id"])["question"] == exam["question"]
    fresh = it.start("MCP")
    assert "新目标" in fresh["question"] and "准备联调" not in fresh["question"]
    other = it.start(project="未登记")
    assert other["selection"] == "岗位方向" and kb.get(other["ref"])["text"] == ITEM
    assert "新目标" not in other["question"]


def test_retake_shows_gains_and_regressions_even_at_same_score(library):
    kb, _ = library
    it = Interview(kb.db, kb)
    exam = it.start("RAG")
    first = it.answer(exam["id"], "向量检索")
    followup = it.followup(exam["id"])
    extra = it.answer(followup["id"], "重排和引用")
    assert extra["gained"] == ["重排", "引用"] and not extra["lost"]
    retake = it.start(retake=exam["id"])
    second = it.answer(retake["id"], "重排和引用")
    assert second["score"] == first["score"] and second["delta"] == 0
    assert second["gained"] == ["重排", "引用"] and second["lost"] == ["向量", "检索"]
    assert "重新遗漏" in second["feedback"]
    report = LearningReview(kb).report(date.today().isoformat())
    assert f"复测比第 {exam['id']} 题 +0 个百分点" in report
    assert f"evermind interview retake {retake['id']}" in report


def test_review_uses_effective_goal_and_never_counts_preferences_as_activity(library):
    kb, _ = library
    memory = Memory(kb.db)
    memory.set("goal", "理解 RAG")
    memory.set("custom", "私人内容")
    memory.set("goal", "新的学习目标")
    # 固定本地日期模拟三次跨日写入，持久化仍使用 UTC。
    with kb.db:
        kb.db.execute(
            """UPDATE learn_memory SET created_at=datetime(
               CASE WHEN version=1 THEN '2026-12-15 23:59:59' ELSE '2026-12-16 00:00:00' END,
               'utc')"""
        )
    summary = LearningReview(kb)
    report = summary.report(DAY)
    assert "知识检索" in report and "理解 RAG" in report
    assert "新的学习目标" not in report and "私人内容" not in report
    assert memory.get("goal") == "新的学习目标"
    assert memory.history("goal", day=DAY)[0]["day"] == DAY
    assert not memory.get("goal", as_of="2026-12-14")
    assert not summary.events("2026-12-16")
    no_study = summary.report("2026-12-16")
    assert "目标 v2" in no_study and "没有可用" in no_study


def test_practice_rotates_sources_and_skips_heading_only_chunks(library, tmp_path):
    kb, _ = library
    file = tmp_path / "second.md"
    file.write_text("# RAG 与权限\n\nEverMind 用 RAG 回查索引与证据。", encoding="utf8")
    kb.import_path(file, day=DAY)
    it = Interview(kb.db, kb)
    first = it.start("RAG")
    assert not kb.get(first["ref"])["text"].startswith("#")
    it.answer(first["id"], kb.get(first["ref"])["text"])
    second = it.start("RAG")
    assert first["ref"] != second["ref"]
    assert not kb.get(second["ref"])["text"].startswith("#")
    it.answer(second["id"], "不清楚")
    weak = it.start()
    assert weak["selection"] == "薄弱项" and weak["ref"] == second["ref"]

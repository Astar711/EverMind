"""End-to-end through the real graph, SQLite, simulated roles and Core. No network."""

import asyncio
import json
from datetime import date

import pytest

from evermind.capabilities.roles import run_role
from evermind.core.types import ModelResponse, ToolCall
from evermind.desk import Desk


@pytest.fixture
def source(tmp_path):
    file = tmp_path / "evidence.md"
    file.write_text(
        "# 选型\n\nEverMind 首版使用 SDK 以观察真实用量。\n\nSDK.max_retries=0\n\n不相关读书计划。",
        encoding="utf8",
    )
    return file


async def test_evidence_ledger_resumption_and_withdrawal(tmp_path, source):
    path = tmp_path / "desk.sqlite"
    with Desk(path) as d:
        [item] = d.kb.import_path(source)
        row = await d.assistant.ask("SDK 重试", pause_after="collect", key="resume")
        assert row["status"] == "paused"
        trace = d.assistant.journal.trace("resume")
        assert [t["node"] for t in trace] == ["plan", "collect"]
        assert {r["role"] for r in trace[-1]["roles"]} == {"bm25", "vector"}
        assert "真实用量" not in json.dumps(trace, ensure_ascii=False)
    with Desk(path) as d:
        outcome = await d.assistant.resume("resume")
        assert "max_retries=0" in outcome["answer"]
        assert "读书计划" not in outcome["answer"]
        logs = d.assistant.journal.trace("resume")
        assert logs[2]["roles"][0]["role"] == "reviewer"
        assert all(
            role["trace"]["total_tokens"] is None
            for step in (logs[1], logs[2])
            for role in step["roles"]
        )
        same = await d.assistant.ask("SDK 重试", key="resume")
        assert same == outcome and d.assistant.journal.trace("resume") == logs
        with pytest.raises(ValueError):
            await d.assistant.ask("new", key="resume")
        source.write_text("SDK.max_retries=3", encoding="utf8")
        assert d.kb.import_path(source)[0]["status"] == "updated"
        assert d.assistant.result("resume")["quality"] == "unknown"
        assert all(
            "max_retries=0" not in r["text"] for r in d.assistant.on_day(date.today().isoformat())
        )
        new = await d.assistant.ask("SDK")
        assert "max_retries=3" in new["answer"]
        assert d.kb.remove(item["source_id"])
        assert not d.assistant.result(new["id"])["citations"]
        assert source.exists()


async def test_steering_failed_search_and_cancel(tmp_path, source):
    with Desk(tmp_path / "state.db") as d:
        d.kb.import_path(source)
        first = await d.assistant.ask("毫不相干的量子材料", pause_after="review")
        assert first["stage"] == "replan"
        result = await d.assistant.resume(first["id"], steer="SDK")
        assert result["citations"] and result["question"] == "SDK"
        dry = await d.assistant.ask("荒漠景区旅游")
        assert dry["quality"] == "unknown"
        assert [e["node"] for e in d.assistant.journal.trace(dry["id"])].count("replan") == 1
        paused = await d.assistant.ask("SDK", pause_after="plan")
        assert d.assistant.journal.cancel(paused["id"])
        with pytest.raises(ValueError):
            await d.assistant.resume(paused["id"])


async def test_skill_and_closed_world_source_filter(tmp_path, source):
    with Desk(tmp_path / "knowledge.sqlite") as d:
        [record] = d.kb.import_path(source)
        other = tmp_path / "secret.txt"
        other.write_text("SDK 重试机密", encoding="utf8")
        d.kb.import_path(other)
        p = tmp_path / "test.json"
        p.write_text('{"name":"test","description":"ok","limit":2}', encoding="utf8")
        d.skills.install(p)
        with pytest.raises(ValueError):
            await d.assistant.ask("SDK", skill="test")
        d.skills.change("test", "enable")
        answer = await d.assistant.ask("SDK", source=record["source_id"], skill="test", team=False)
        assert 0 < len(answer["citations"]) <= 2 and "机密" not in answer["answer"]
        assert d.assistant.journal.trace(answer["id"])[1]["roles"][0]["role"] == "hybrid"
        with pytest.raises(ValueError):
            await d.assistant.ask("SDK", deep=True, source=record["source_id"])
        p.write_text('{"name":"test","description":"bad","command":"run"}', encoding="utf8")
        with pytest.raises(ValueError):
            d.skills.install(p)


async def test_conflicts_respect_scope_on_resume_and_read(tmp_path, source):
    with Desk(tmp_path / "scope.db") as d:
        [first] = d.kb.import_path(source, day="2026-12-01")
        row = await d.assistant.ask("SDK.max_retries", source=first["source_id"])
        early = await d.assistant.ask("SDK.max_retries", until="2026-12-01", pause_after="plan")
        newer = tmp_path / "new.md"
        newer.write_text("SDK.max_retries=3", encoding="utf8")
        d.kb.import_path(newer, day="2026-12-02")
        assert (await d.assistant.resume(early["id"]))["quality"] == "extractive"
        assert d.assistant.result(row["id"])["quality"] == "extractive"
        assert (await d.assistant.ask("SDK.max_retries"))["quality"] == "conflict"


async def test_retry_and_resume_respect_manifest(tmp_path):
    with Desk(tmp_path / "manifest.db") as d:
        path = tmp_path / "scope.json"
        original = dict(name="scope", description="test", mode="bm25")
        path.write_text(json.dumps(original))
        d.skills.install(path)
        d.skills.change("scope", "enable")
        row = await d.assistant.ask("unknown", skill="scope", pause_after="replan")
        assert d.assistant.journal.trace(row["id"])[-1]["roles"] == ["bm25"]
        path.write_text(json.dumps(original | {"mode": "vector"}))
        d.skills.install(path)
        d.skills.change("scope", "enable")
        with pytest.raises(ValueError, match="技能配置已变更"):
            await d.assistant.resume(row["id"])


async def test_requested_metric_needs_value_unit_and_percentile(tmp_path):
    note = tmp_path / "stats.md"
    with Desk(tmp_path / "test.db") as d:
        for content in ["本地队列计划测 P95 延迟", "本地队列 P90 延迟 65ms"]:
            note.write_text(content, encoding="utf8")
            d.kb.import_path(note)
            result = await d.assistant.ask("本地队列的P95延迟是多少？")
            assert result["quality"] == "unknown"
        note.write_text("本地队列的P95延迟是多少？本地队列 P95 延迟 88 毫秒。", encoding="utf8")
        d.kb.import_path(note)
        assert "88 毫秒" in (await d.assistant.ask("本地队列的P95延迟是多少？"))["answer"]


async def test_concept_definition_does_not_require_a_measurement(tmp_path):
    note = tmp_path / "metrics.md"
    note.write_text("召回率指命中的相关材料占全部相关材料的比例。", encoding="utf8")
    with Desk(tmp_path / "metrics.db") as d:
        d.kb.import_path(note)
        assert (await d.assistant.ask("召回率是什么？"))["quality"] == "extractive"
        assert (await d.assistant.ask("上周召回率是多少？"))["quality"] == "unknown"


def test_index_includes_questions_outside_recent_history_page(tmp_path):
    with Desk(tmp_path / "test.db") as d:
        journal = d.assistant.journal
        for i in range(101):
            state = {"question": f"第{i}题", "request": {}}
            key = journal.create("training", state)["id"]
            journal.save(key, journal.acquire(key), state, "end", {"node": "publish"}, "completed")
        assert d.assistant.index_questions("training")["count"] == 101
        assert d.kb.search("第0题")[0]["text"] == "第0题"


async def test_conflict_and_research(tmp_path, source):
    with Desk(tmp_path / "research.db") as d:
        d.kb.import_path(source)
        p = tmp_path / "other.txt"
        p.write_text("SDK.max_retries=2", encoding="utf8")
        d.kb.import_path(p)
        news = tmp_path / "public.json"
        news.write_text(
            json.dumps(
                [
                    dict(
                        id="h1",
                        title="SDK 重大更新",
                        url="https://example.org/h1",
                        summary="SDK 支持新的超时策略",
                    )
                ]
            ),
            encoding="utf8",
        )
        d.monitor.set_quiet(0, 0)
        sid = d.monitor.subscribe(str(news), "技术", keywords="SDK")
        assert d.monitor.poll()[0]["alerts"] == 1
        assert d.monitor.poll()[0]["new"] == 0
        row = await d.assistant.ask("SDK 重试情况", deep=True)
        assert row["quality"] == "conflict" and all(row["channels"].values())
        assert "待验证" in row["answer"] and "example.org" in row["answer"]
        d.monitor.unsubscribe(sid)
        assert "example.org" not in d.assistant.result(row["id"])["answer"]


async def test_role_rejects_future_reference():
    class Fabricate:
        destination = "local"

        async def complete(self, messages, **kwargs):
            if len(messages) == 2:
                return ModelResponse(
                    tool_calls=[
                        ToolCall(id="first", name="search_sources", arguments={"query": "q"}),
                        ToolCall(
                            id="forged",
                            name="propose_progress",
                            arguments={"refs": ["future"], "state": "found"},
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            return ModelResponse(content="done", finish_reason="stop")

    result = await run_role("test", "q", lambda _: ["future"], model=Fabricate())
    assert not result["refs"] and result["status"] == "failed"
    assert result["trace"]["blocked"] == 1


async def test_run_owner_and_partial_rollback(source, tmp_path):
    path = tmp_path / "concurrent.db"
    with Desk(path) as d, Desk(path) as other:
        d.kb.import_path(source)
        row = await d.assistant.ask("SDK", pause_after="plan")
        token = d.assistant.journal.acquire(row["id"])
        with pytest.raises(ValueError):
            await other.assistant.ask("other")
        assert other.assistant.journal.cancel(row["id"])
        with pytest.raises(ValueError):
            d.assistant.journal.save(row["id"], token, {}, "publish", {"node": "review"})
        a, b = await asyncio.gather(
            d.assistant.ask("SDK", session="a"), other.assistant.ask("SDK", session="b")
        )
        assert a["id"] != b["id"] and a["status"] == b["status"] == "completed"


def test_scheduled_research_and_review(source, tmp_path):
    with Desk(tmp_path / "cron.db") as d:
        d.kb.import_path(source)
        d.scheduler.schedule("research", 0, {"question": "SDK"})
        d.scheduler.schedule("review", 0)
        d.scheduler.schedule("scan", 0, {"directory": str(source.parent)})
        results = d.tick()
        assert len(results) == 3 and all(r["status"] == "completed" for r in results), results
        assert not d.tick()
        [run] = d.assistant.journal.list()
        assert "SDK" in d.assistant.result(run["id"])["answer"]


async def test_mcp_restricted_and_revocable(source, tmp_path):
    from evermind.interfaces.mcp import build_server

    path = tmp_path / "mcp.db"
    with Desk(path) as d:
        [item] = d.kb.import_path(source)
        mcp = build_server(path, item["source_id"])
        assert [t.name for t in await mcp.list_tools()] == ["search_notes"]
        data = await mcp.call_tool("search_notes", {"query": "SDK"})
        assert "max_retries" in str(data) and str(source) not in str(data)
        d.kb.remove(item["source_id"])
        with pytest.raises(Exception, match="重新授权"):
            await mcp.call_tool("search_notes", {"query": "SDK"})

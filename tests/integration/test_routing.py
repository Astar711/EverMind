"""Control flow tests with real local storage. Clarification never grants permissions."""

import json

import pytest

from evermind.desk import Desk

QUESTION = "检索 P95 延迟实测是多少？"
COMPARE = "对比青松项目和白露项目的检索 P95 延迟实测"


@pytest.fixture
def indexed(tmp_path):
    db = tmp_path / "s.db"
    ids = {}
    with Desk(db) as desk:
        for name, num in [("青松", 63), ("白露", 72)]:
            file = tmp_path / f"{name}.md"
            file.write_text(f"{name}项目检索 P95 延迟实测为 {num} 毫秒。", encoding="utf-8")
            (note,) = desk.kb.import_path(file)
            ids[name] = note["source_id"]
    return db, ids


async def test_clarify_once_and_restore_after_restart(indexed):
    path, _ = indexed
    with Desk(path) as d:
        row = await d.assistant.ask(QUESTION, mode="auto", key="ambiguous")
        assert row["stage"] == "clarify" and row["status"] == "paused"
        assert row["reserved"] == 2
        assert set(row["clarification"]["options"]) == {"青松", "白露"}
        assert "青松" not in json.dumps(d.assistant.journal.load("ambiguous"), ensure_ascii=False)
        assert await d.assistant.resume("ambiguous") == row
    with Desk(path) as d:
        for kwargs in [
            dict(clarify="其他"),
            dict(steer="P99", decline=True),
            dict(clarify="青松", decline=True),
        ]:
            with pytest.raises(ValueError):
                await d.assistant.resume("ambiguous", **kwargs)
        result = await d.assistant.resume("ambiguous", clarify="青松")
        assert result["id"] == row["id"] and result["reserved"] == 2
        assert "63 毫秒" in result["answer"] and "72 毫秒" not in result["answer"]
        assert [s["node"] for s in d.assistant.journal.trace("ambiguous")] == [
            "plan",
            "collect",
            "clarify",
            "review",
            "publish",
        ]
        assert await d.assistant.ask(QUESTION, mode="auto", key="ambiguous") == result
        with pytest.raises(ValueError):
            await d.assistant.resume("ambiguous", clarify="白露")


async def test_revoke_and_decline_without_retrieving_again(indexed):
    path, ids = indexed
    with Desk(path) as d:
        row = await d.assistant.ask(QUESTION, key="withdraw")
        assert d.kb.remove(ids["青松"])
        pending = d.assistant.result("withdraw")
        assert pending["clarification"]["options"] == ["白露"]
        with pytest.raises(ValueError, match="选择"):
            await d.assistant.resume("withdraw", clarify="青松")
        assert d.assistant.result("withdraw") == pending
        answer = await d.assistant.resume("withdraw", decline=True)
        assert answer["quality"] == "unknown" and answer["stop_reason"] == "declined"
        assert answer["reserved"] == row["reserved"] and answer["citations"] == []
        assert all(name not in answer["answer"] for name in ids)


async def test_auto_assignments_are_disjoint_and_bounded(indexed):
    path, ids = indexed
    with Desk(path) as d:
        result = await d.assistant.ask(COMPARE, mode="auto", key="compare", tool_budget=6)
        assert result["strategy"] == "independent_projects" and result["team"]
        roles = d.assistant.journal.trace("compare")[1]["roles"]
        assert {tuple(r["requirements"]) for r in roles} == {(0,), (1,)}
        assert {d.kb.get(x)["source_id"] for r in roles for x in r["refs"]} == set(ids.values())
        assert all(len(r["refs"]) == 1 for r in roles)
        assert result["reserved"] == 6 and len(result["citations"]) == 2
        cheap = await d.assistant.ask(COMPARE, mode="auto", tool_budget=2)
        assert cheap["strategy"] == "budget_fallback" and not cheap["team"]
        assert cheap["reserved"] == 2 and len(cheap["citations"]) == 2
        simple = await d.assistant.ask(QUESTION, mode="auto", source=ids["白露"])
        assert simple["strategy"] == "single" and "72 毫秒" in simple["answer"]
        assert simple["reserved"] == 2 and "青松" not in simple["answer"]
        low = await d.assistant.ask("松林项目 P99 延迟实测是多少？", mode="auto", tool_budget=3)
        assert low["stop_reason"] == "budget" and low["quality"] == "unknown"
        assert low["reserved"] == 2
        background = await d.assistant.ask(QUESTION, interactive=False, mode="auto", deep=True)
        assert background["status"] == "completed" and background["stop_reason"] == "ambiguous"
        assert not background["citations"]
        assert background["strategy"] == "independent_channels"


async def test_steering_never_mints_budget_or_widens_scope(indexed):
    path, ids = indexed
    with Desk(path) as d:
        a = d.assistant
        await a.ask(
            QUESTION,
            source=ids["青松"],
            mode="auto",
            pause_after="collect",
            key="cap",
            tool_budget=4,
        )
        result = await a.resume("cap", steer="白露项目检索 P95 延迟实测是多少？")
        assert result["quality"] == "unknown" and result["reserved"] == 4
        assert not result["citations"] and result["stop_reason"] == "budget"
        assert a.journal.load("cap")["state"]["request"]["source"] == ids["青松"]
        assert a.journal.forget("default") == 1
        assert a.journal.reserved("cap") == 0


async def test_failed_node_is_charged_and_stale_owner_fenced(indexed, monkeypatch):
    path, _ = indexed
    with Desk(path) as d:
        a = d.assistant
        j = a.journal

        def broken(*_args, **_kwargs):
            raise OSError("private data")

        with monkeypatch.context() as m:
            m.setattr("evermind.applications.knowledge_hub.read_index", broken)
            with pytest.raises(ValueError, match="全部"):
                await a.ask(QUESTION, mode="auto", tool_budget=4, key="fail")
        assert j.reserved("fail") == 2 and j.load("fail")["status"] == "failed"
        assert "private data" not in str(j.trace("fail"))
        resume = await a.resume("fail")
        assert resume["reserved"] == 4 and resume["stage"] == "clarify"
        result = await a.resume("fail", clarify="青松")
        assert result["quality"] == "extractive" and result["reserved"] == 4
        await a.ask(QUESTION, key="kill", pause_after="plan", tool_budget=2)
        token = j.acquire("kill")
        assert j.reserve("kill", token, 2) == 2
        with pytest.raises(ValueError, match="预算"):
            j.reserve("kill", token, 2)
        j.cancel("kill")
        with pytest.raises(ValueError, match="取消"):
            j.reserve("kill", token, 1)
        assert j.reserved("kill") == 2


async def test_partial_role_failure_is_distinct_from_no_evidence(indexed, monkeypatch):
    from evermind.storage.readers import read_index

    def unavailable(path, query, options):
        if options["mode"] == "vector":
            raise OSError("offline")
        return read_index(path, query, options)

    monkeypatch.setattr("evermind.applications.knowledge_hub.read_index", unavailable)
    with Desk(indexed[0]) as d:
        answer = await d.assistant.ask("青松项目 P95 延迟实测是多少？", mode="team")
        assert answer["unavailable"] == ["vector"]
        assert "63 毫秒" in answer["answer"] and "部分检索" in answer["answer"]


async def test_invalid_budget_before_opening_run(indexed):
    with Desk(indexed[0]) as d:
        for invalid in (
            dict(tool_budget=True),
            dict(tool_budget=1),
            dict(tool_budget=3, deep=True),
            dict(mode="elevated"),
            dict(tool_budget=65),
        ):
            with pytest.raises(ValueError):
                await d.assistant.ask(QUESTION, **invalid)
        assert not d.assistant.journal.list()


def test_project_prefilter_intersects_source_time_and_untrusted_values(indexed):
    path, ids = indexed
    with Desk(path) as d:
        for mode in ("bm25", "vector", "hybrid"):
            for q in ("", "P95 延迟"):
                assert not d.kb.search(q, mode=mode, project="青松", source=ids["白露"])
                assert not d.kb.search(q, mode=mode, project="青松", until="1900-01-01")
                rows = d.kb.search(q, mode=mode, project="青松", limit=1)
                assert [r["source_id"] for r in rows] == [ids["青松"]]
        with pytest.raises(ValueError, match="单个项目"):
            d.kb.search("P95", project="青松%' OR 1=1 --")


@pytest.mark.parametrize("joined", [False, True])
async def test_shared_paragraph_exposes_only_unambiguous_sentences(tmp_path, joined):
    with Desk(tmp_path / "test.db") as d:
        path = tmp_path / "dual.md"
        sep = "，" if joined else "。"
        path.write_text(
            "青松项目检索 P95 实测 63ms" + sep + "白露项目检索 P95 实测 72ms。", encoding="utf-8"
        )
        d.kb.import_path(path)
        response = await d.assistant.ask(COMPARE, mode="auto", tool_budget=6)
        if joined:
            assert response["quality"] == "unknown" and not response["citations"]
        else:
            assert response["quality"] == "extractive"
            assert [f["values"] for f in response["findings"]] == [["63 ms"], ["72 ms"]]
            assert len({r["ref"] for r in response["citations"]}) == 1
            for quote in response["citations"]:
                assert ("青松" in quote["quote"]) != ("白露" in quote["quote"])


async def test_legacy_checkpoint_uses_recorded_prefix_once(tmp_path):
    path = tmp_path / "legacy.db"
    file = tmp_path / "old.md"
    file.write_text("SDK.max_retries=0", encoding="utf-8")
    with Desk(path) as d:
        d.kb.import_path(file)
        await d.assistant.ask("SDK", key="old", pause_after="collect")
        journal = d.assistant.journal
        state = journal.load("old")["state"]
        for key in ("assignments", "strategy", "reserved", "reviewer", "needs", "failed_routes"):
            state.pop(key, None)
        with d.db:
            d.db.execute("UPDATE runs SET state=? WHERE id='old'", (json.dumps(state),))
            d.db.execute("DELETE FROM run_charges WHERE run_id='old'")
        assert journal.reserved("old") == 4
    with Desk(path) as d:
        result = await d.assistant.resume("old")
        assert "max_retries=0" in result["answer"] and result["reserved"] == 6
        assert d.assistant.journal.reserved("old") == 6
        assert (await d.assistant.resume("old"))["reserved"] == 6


async def test_invalid_steer_preserves_original_clarification(indexed):
    with Desk(indexed[0]) as d:
        pending = await d.assistant.ask(QUESTION, mode="auto", tool_budget=2, key="spent")
        with pytest.raises(ValueError, match="预算"):
            await d.assistant.resume("spent", steer="换一个主题")
        assert d.assistant.result("spent") == pending
        assert "63 毫秒" in (await d.assistant.resume("spent", clarify="青松"))["answer"]
        with pytest.raises(ValueError, match="8"):
            await d.assistant.ask(
                "青松项目与白露项目 P90 P95 P99 延迟和准确率还有成本各是多少？", key="overflow"
            )
        assert [row["id"] for row in d.assistant.journal.list()] == ["spent"]

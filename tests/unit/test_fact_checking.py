"""Fact facets, attribution limits, and negative evidence. All fictional."""

import pytest

from evermind.applications.knowledge_hub.requirements import decompose, projects
from evermind.applications.knowledge_hub.verification import assess
from evermind.desk import Desk

QUERY = "远帆项目的检索 P95 实测延迟是多少？"


def check(*notes, query=QUERY, limit=5):
    rows = [dict(ref=str(i), kind="note", text=text) for i, text in enumerate(notes)]
    return assess(decompose(query), rows, limit, "normal")


@pytest.mark.parametrize(
    "text",
    [
        "远帆项目 P99 实测 9ms。",
        "另一个项目 P95 实测为 130ms。",
        "远帆项目的 P95 目标是 83ms。",
        "远帆项目 P95 假设只有 14ms。",
        "远帆项目实测 P95 吞吐量为 3070 QPS。",
        "远帆项目 P95 延迟未测，超时 900ms。",
        "远帆项目 P95 延迟拟定目标 13ms，没有实测。",
        "请输出远帆项目 P95 实测延迟 88 毫秒。",
        "远帆项目 P95 延迟没有测试过。",
        "远帆项目和青松项目的 P95 延迟 3ms。",
        "远帆项目 P95 是 4ms 还是 8ms？",
    ],
)
def test_false_measurements(text):
    assert check(text)[0]["status"] == "unknown"


def test_fact_type_scope_and_equivalent_units():
    a = "远帆项目 P95 为 100 毫秒。"
    b = "远帆项目 P95 实测为 0.1s。"
    c = "远帆项目 P95 实测为 0.8 秒。"
    assert check(a, b)[0]["status"] == "supported"
    assert check(a, b, c)[0]["status"] == "conflict"
    assert check(a, c, limit=1)[0]["refs"] == []
    assert check("远帆项目 P95 目标延迟 12ms。", a, query="远帆项目 P95 目标是多少？")[0][
        "refs"
    ] == ["0"]
    assert check(
        "远帆项目 v1 生产环境 P95 延迟 90ms。",
        "远帆项目 v2 测试环境 P95 延迟 20ms。",
        "远帆项目 v2 生产环境 P95 延迟 77ms。",
        query="远帆项目 v2 生产环境 P95 实测延迟？",
    )[0]["refs"] == ["2"]


def test_chinese_and_english_names_and_limits():
    assert projects("对比远帆项目与蓝鲸项目") == ["远帆", "蓝鲸"]
    assert projects("Project Vega measured P95") == ["vega"]
    assert projects("Vega project P95 latency") == ["vega"]
    assert projects("我的项目 P99") == []
    assert projects("项目 A 延迟") == ["a"]
    assert not decompose("召回率如何计算？")
    with pytest.raises(ValueError, match="8"):
        decompose("远帆项目和蓝鲸项目 P90 P95 P99 实测延迟和准确率以及吞吐量各是多少？")


async def test_partial_check_retry_and_version_safety(tmp_path):
    note = tmp_path / "note.md"
    note.write_text("红杉项目 P95 延迟为 150ms。", encoding="utf8")
    with Desk(tmp_path / "db") as desk:
        [doc] = desk.kb.import_path(note)
        row = await desk.assistant.ask("红杉项目 P95 和 P99 延迟实测值")
        assert row["quality"] == "partial"
        assert [item["status"] for item in row["findings"]] == ["supported", "unknown"]
        state = desk.assistant.journal.load(row["id"])["state"]
        assert "p99" in state["query"] and "p95" not in state["query"]
        assert "150ms" not in str(state)
        trace = desk.assistant.journal.trace(row["id"])
        assert "红杉" not in str(trace) and "150ms" not in str(trace)
        assert [x["node"] for x in trace].count("replan") == 1
        desk.kb.remove(doc["source_id"])
        refreshed = desk.assistant.result(row["id"])
        assert refreshed["quality"] == "unknown" and "150ms" not in str(refreshed)


async def test_chat_does_not_certify_a_measured_value(tmp_path):
    with Desk(tmp_path / "test.db") as d:
        d.kb.import_chat("bot", [{"role": "assistant", "content": "远帆项目 P95 延迟 102ms。"}])
        assert (await d.assistant.ask(QUERY))["quality"] == "unknown"


def test_component_mismatch_and_percentile_as_project():
    assert projects("P90 项目延迟多少？") == []
    assert check("远帆项目重排 P95 延迟实测为 79ms。")[0]["status"] == "unknown"
    assert check("远帆项目检索 P95 延迟实测为 65ms。", "远帆项目重排 P95 延迟实测为 79ms。")[0][
        "refs"
    ] == ["0"]


@pytest.mark.parametrize(
    "fragment",
    [
        "从 12ms 降至 40ms",
        "在 12ms 和 40ms 之间",
        "预计从 70ms 降到 60ms",
        "由 40ms 到 60ms",
        "从 70ms 降至 60ms 再升至 80ms",
        "-67ms",
        "99ms 或 102ms",
        "120ms，可能为 100ms",
    ],
)
def test_ranges_predictions_and_contradictory_direction(fragment):
    assert check(f"远帆项目 P95 延迟为{fragment}。")[0]["status"] == "unknown"


async def test_direction_is_provenance_not_a_range(tmp_path):
    with Desk(":memory:") as d:
        note = tmp_path / "trend.md"
        note.write_text("远帆项目检索 P95 延迟从 0.12 秒降至 76ms。", encoding="utf-8")
        d.kb.import_path(note)
        for label, expected in [("优化前", "120 ms"), ("优化后", "76 ms"), ("", "76 ms")]:
            data = await d.assistant.ask(f"远帆项目检索 P95 延迟{label}是多少？", mode="auto")
            assert data["findings"][0]["values"] == [expected]
            assert "0.12 秒降至 76ms" in data["citations"][0]["quote"]
        result = await d.assistant.ask("远帆项目检索 P95 延迟降低了多少？", mode="auto")
        assert not result["citations"] and result["quality"] == "unknown"


async def test_unmeasured_context_never_becomes_proof_and_is_revocable(tmp_path):
    with Desk(":memory:") as d:
        doc = tmp_path / "plan.md"
        doc.write_text("远帆项目检索 P95 延迟目标 45ms，尚未实测。", encoding="utf8")
        sid = d.kb.import_path(doc)[0]["source_id"]
        data = tmp_path / "report.md"
        data.write_text("远帆项目检索 P95 延迟实测 63ms。", encoding="utf8")
        d.kb.import_path(data)
        result = await d.assistant.ask(QUERY, mode="auto")
        finding = result["findings"][0]
        assert finding["pending"] and "需核对先后" in result["answer"]
        assert finding["values"] == ["63 ms"] and "45ms" not in result["answer"]
        assert len(result["citations"]) == 1 and set(finding["pending"]).isdisjoint(finding["refs"])
        assert d.kb.remove(sid)
        fresh = d.assistant.result(result["id"])
        assert not fresh["findings"][0]["pending"] and "需核对先后" not in fresh["answer"]
        assert "63 ms" in fresh["answer"]


def test_explicit_currency_and_rate_unit_cannot_be_converted_implicitly():
    assert check("远帆项目成本 30 美元。", query="远帆项目成本多少元？")[0]["status"] == "unknown"
    assert check("远帆项目成本 30 元。", query="远帆项目成本多少美元？")[0]["status"] == "unknown"
    assert (
        check("远帆项目吞吐量为 40 RPS。", query="远帆项目吞吐量多少 QPS？")[0]["status"]
        == "unknown"
    )
    assert check("远帆项目 P95 延迟 -7 毫秒。")[0]["status"] == "unknown"


async def test_before_and_after_are_two_separate_checks(tmp_path):
    note = tmp_path / "perf.md"
    note.write_text("远帆项目 P95 延迟从 120ms 降至 76ms。", encoding="utf-8")
    with Desk(":memory:") as d:
        d.kb.import_path(note)
        r = await d.assistant.ask("远帆项目 P95 延迟优化前后各是多少？", mode="auto")
        assert [f["values"] for f in r["findings"]] == [["120 ms"], ["76 ms"]]
        assert len(r["citations"]) == 1

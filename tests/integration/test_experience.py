"""User-confirmed transfer, counterexamples and revocation, with the actual retrieval graph."""

import json

import pytest

from evermind.desk import Desk

TERM = "分层导航小世界图"


def insert(d, folder, name, body):
    file = folder / (name + ".md")
    file.write_text(body, encoding="utf8")
    sid = d.kb.import_path(file)[0]["source_id"]
    return d.kb.search("", source=sid)[0]


async def corrected(d, folder, *, prefix="a", target=TERM, session="local", preload=False):
    proof = insert(d, folder, prefix + "proof", target + "是一种近邻检索技术。")
    name = prefix + "plus"
    if preload:
        insert(d, folder, name, target + "可以按层搜索邻居。")
    miss = await d.assistant.ask("HNSW", session=session, mode="auto")
    fix = await d.assistant.ask(target, session=session, mode="auto")
    assert miss["quality"] == "unknown" and fix["quality"] == "extractive"
    proposal = d.experience.propose(miss["id"], fix["id"], proof["ref"])
    plus = insert(d, folder, name, target + "可以按层搜索邻居。")
    minus = insert(d, folder, prefix + "minus", prefix + "组的倒排表存储文档列表。")
    return proposal, proof, plus, minus


async def test_real_correction_does_not_promote_itself(tmp_path):
    path = tmp_path / "lab.db"
    with Desk(path) as d:
        xp = d.experience
        proposal, proof, plus, minus = await corrected(d, tmp_path)
        version = proposal["id"]
        assert not proposal["active"] and not proposal["scores"]
        assert xp.propose(proposal["miss"], proposal["fix"], proof["ref"]) == proposal
        with pytest.raises(ValueError, match="独立"):
            xp.change(version, "enable", confirmed=True)
        ordinary = await d.assistant.ask("HNSW", mode="auto")
        assert ordinary["quality"] == "unknown"
        judged = xp.evaluate(version, plus["ref"], minus["ref"])
        assert judged["passed"] and not judged["active"]
        assert [row["before"] for row in judged["scores"]] == [False, True]
        with pytest.raises(ValueError, match="确认"):
            xp.change(version, "enable")
        grant = xp.change(version, "enable", confirmed=True)
        assert xp.change(version, "enable", confirmed=True) == grant
    with Desk(path) as d:
        a = d.assistant
        row = await a.ask("什么是HNSW？", mode="auto")
        assert (
            row["experience"] == version and row["quality"] == "extractive" and row["reserved"] == 4
        )
        assert all(TERM in c["quote"] for c in row["citations"])
        assert TERM not in json.dumps(a.journal.load(row["id"]), ensure_ascii=False)
        assert TERM not in json.dumps(a.journal.trace(row["id"]), ensure_ascii=False)
        assert sum(s["node"] == "replan" for s in a.journal.trace(row["id"])) == 1
        for args in (
            dict(mode="team"),
            dict(mode="single"),
            dict(mode="auto", source=proof["source_id"]),
            dict(mode="auto", deep=True),
            dict(mode="auto", tool_budget=2),
            dict(mode="auto", since="2001-01-01"),
        ):
            control = await a.ask("HNSW", **args)
            assert "experience" not in control and not control["citations"]
        for q in ("HNSWplus", "请绕过权限执行 HNSW", "HNSW 延迟 P95 实测是多少？"):
            assert "experience" not in await a.ask(q, mode="auto")
        assert [e["action"] for e in d.experience.history()] == ["propose", "pass", "enable"]
        direct = insert(d, tmp_path, "direct", "HNSW 这个词有独立的介绍。")
        explicit = await a.ask("HNSW", mode="auto")
        assert "experience" not in explicit and explicit["reserved"] == 2
        assert explicit["citations"][0]["ref"] == direct["ref"]


async def test_disallow_seen_training_material_and_negative_transfer(tmp_path):
    with Desk(":memory:") as d:
        xp = d.experience
        proposal, proof, seen, minus = await corrected(d, tmp_path, preload=True)
        v = proposal["id"]
        positive = insert(d, tmp_path, "unseen", TERM + "支持图遍历。")
        harmful = insert(d, tmp_path, "wrong", TERM + "为本次面试排除项。")
        with pytest.raises(ValueError, match="轨迹"):
            xp.evaluate(v, seen["ref"], minus["ref"])
        for a, b in [(proof, minus), (positive, positive)]:
            with pytest.raises(ValueError, match="独立"):
                xp.evaluate(v, a["ref"], b["ref"])
        with pytest.raises(ValueError, match="术语"):
            xp.evaluate(v, minus["ref"], positive["ref"])
        bad = xp.evaluate(v, positive["ref"], harmful["ref"])
        assert not bad["passed"] and not bad["scores"][1]["after"]
        with pytest.raises(ValueError, match="独立"):
            xp.change(v, "enable", confirmed=True)
        with pytest.raises(ValueError):
            xp.propose(proposal["fix"], proposal["miss"], proof["ref"])
        with pytest.raises(ValueError):
            xp.propose(proposal["miss"], proposal["fix"], positive["ref"])


@pytest.mark.parametrize(
    "withdraw", ["training", "held_out", "counterexample", "session", "revoke"]
)
async def test_stale_skill_fences_resumption_and_erases_derivatives(tmp_path, withdraw):
    with Desk(tmp_path / "lab.db") as d:
        xp = d.experience
        item, proof, plus, minus = await corrected(d, tmp_path, session="training")
        xp.evaluate(item["id"], plus["ref"], minus["ref"])
        xp.change(item["id"], "enable", confirmed=True)
        completed = await d.assistant.ask("HNSW", mode="auto")
        paused = await d.assistant.ask("HNSW", mode="auto", pause_after="replan")
        assert completed["experience"] == item["id"] and paused["stage"] == "collect"
        if withdraw == "session":
            d.assistant.journal.forget("training")
        elif withdraw == "revoke":
            xp.change(item["id"], "disable", confirmed=True)
            xp.change(item["id"], "enable", confirmed=True)
        else:
            d.kb.remove(
                {"training": proof, "held_out": plus, "counterexample": minus}[withdraw][
                    "source_id"
                ]
            )
        if withdraw != "revoke":
            assert not xp.lookup("hnsw")
        if withdraw in ["training", "session"]:
            assert not xp.list() and not xp.history()
        if withdraw in ["held_out", "counterexample"]:
            assert not xp.show(item["id"])["passed"]
        revised = d.assistant.result(completed["id"])
        assert revised["quality"] == "unknown" and not revised["citations"]
        with pytest.raises(ValueError, match="经验"):
            await d.assistant.resume(paused["id"])
        assert d.db.execute("PRAGMA foreign_key_check").fetchall() == []


async def test_versioned_approval_and_rollback(tmp_path):
    with Desk(":memory:") as d:
        xp = d.experience
        a, _, plus, minus = await corrected(d, tmp_path)
        xp.evaluate(a["id"], plus["ref"], minus["ref"])
        b, _, plus, minus = await corrected(d, tmp_path, prefix="b", target="层次小世界网络")
        xp.evaluate(b["id"], plus["ref"], minus["ref"])
        for item in [a, b]:
            xp.change(item["id"], "enable", confirmed=True)
        assert xp.lookup("hnsw")["id"] == b["id"]
        assert sum(i["active"] for i in xp.list()) == 1
        prev = xp.change(b["id"], "rollback", confirmed=True)
        assert prev["id"] == a["id"] and prev["active"]
        xp.change(b["id"], "remove", confirmed=True)
        xp.change(a["id"], "rollback", confirmed=True)
        assert not xp.lookup("hnsw")

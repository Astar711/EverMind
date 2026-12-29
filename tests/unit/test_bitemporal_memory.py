"""Late facts, future preferences and same-day corrections must not corrupt old reports."""

from contextlib import closing
from datetime import date, timedelta

import pytest

from evermind.desk import Desk
from evermind.storage import connect

TODAY = date.today()


def day(delta):
    return (TODAY + timedelta(days=delta)).isoformat()


def recorded(db, key, version, when):
    # Only fixtures control system time. Production never accepts a registration timestamp.
    with db:
        db.execute(
            "UPDATE learn_memory SET created_at=datetime(? || ' 12:00:00','utc') "
            "WHERE key=? AND version=?",
            (when, key, version),
        )


def test_old_db_works_without_altering_its_rows(tmp_path):
    path = tmp_path / "old.db"
    with closing(connect(path)) as db, db:
        db.execute("""CREATE TABLE learn_memory (
            key TEXT NOT NULL,version INTEGER NOT NULL,value TEXT,restored_from INTEGER,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,PRIMARY KEY (key, version))""")
        db.execute("INSERT INTO learn_memory(key,version,value) VALUES('role',1,'后端')")
        recorded(db, "role", 1, day(-8))
        before = tuple(db.execute("SELECT * FROM learn_memory").fetchone())
    with Desk(path) as d:
        m = d.memory
        assert m.get("role", as_of=day(-8)) == "后端" and not m.get("role", as_of=day(-9))
        assert tuple(d.db.execute("SELECT * FROM learn_memory").fetchone()) == before
        m.set("role", "Agent 开发", effective=day(-4), reason="本人补录")
        pair = m.compare("role", day(-3))
        assert pair["changed"] and pair["then"]["value"] == "后端"
        assert pair["revised"]["value"] == "Agent 开发"
        assert pair["revised"]["reason"] == "本人补录"
        assert m.get("role", valid_on=day(-5)) == "后端"
        assert m.get("role", valid_on=day(-3), known_on=day(-2)) == "后端"
        assert m.get("role", valid_on=day(-3)) == "Agent 开发"
        assert m.history("role", day=day(0))[0]["version"] == 2
        assert d.db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_future_schedule_and_temporary_tombstone():
    with Desk(":memory:") as d:
        m = d.memory
        m.set("focus", "RAG", effective=day(-20))
        m.set("focus", "MCP", effective=day(3))
        row = m.set("focus", "工具", effective=day(-2))
        assert row["valid_until"] == day(3) and row["inferred_end"]
        assert m.get("focus") == "工具" and m.get("focus", valid_on=day(3)) == "MCP"
        tomb = m.rollback("focus", 0, effective=day(-1), until=day(1))
        assert tomb["restored_from"] == 0 and m.current() == []
        assert m.lookup("focus")["version"] == 4
        assert m.get("focus", valid_on=day(-2)) == "工具"
        assert m.get("focus", valid_on=day(1)) == "工具"
        assert m.get("focus", through_version=3) == "工具"
        assert m.get("focus", through_version=0) == ""
        assert m.current(valid_on=day(3))[0]["value"] == "MCP"
        assert m.rollback("focus", 1)["version"] == 5
        assert m.get("focus") == "RAG" and m.get("focus", valid_on=day(3)) == "MCP"
        assert len(m.history()) == 5


def test_review_as_known_vs_corrected_without_adding_activity():
    with Desk(":memory:") as d:
        m = d.memory
        m.set("goal", "学习检索")
        recorded(d.db, "goal", 1, day(-7))
        m.set("goal", "学习工具校验", effective=day(-4), reason="私人说明")
        m.set("private", "私密记录", effective=day(-4))
        review = d.review
        target = day(-3)
        assert not review.events(target)
        assert "学习工具校验" in review.report(target, corrected=True)
        review.record(target, "模拟调用", "核对权限", status="practice")
        old = review.report(target)
        new = review.report(target, corrected=True)
        assert "学习检索" in old and "学习工具校验" not in old
        assert "当时 学习检索 → 修订后 学习工具校验" in new and "v2" in new
        assert "私密记录" not in new and "私人说明" not in new and len(review.events(target)) == 1


def test_bad_date_or_restore_never_partially_appends():
    with Desk(":memory:") as d:
        m = d.memory
        m.set("goal", "基础")
        for kw in [
            dict(effective=day(1), until=day(1)),
            dict(until=day(-1)),
            dict(effective="not-a-date"),
            dict(effective="2026-02-29"),
            dict(reason="x" * 241),
        ]:
            with pytest.raises(ValueError):
                m.set("goal", "失效", **kw)
        for kw in [
            dict(valid_on=day(0), as_of=day(0)),
            dict(through_version=True),
            dict(known_on="bad"),
        ]:
            with pytest.raises(ValueError):
                m.get("goal", **kw)
        with pytest.raises(ValueError):
            m.compare("goal", day(1))
        assert len(m.history()) == 1
        assert d.db.execute("SELECT COUNT(*) FROM learn_periods").fetchone()[0] == 1

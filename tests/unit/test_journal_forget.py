"""用两个数据库连接在查询和删除之间尝试抢占，不依赖线程调度或睡眠。"""

import sqlite3
from contextlib import closing

import pytest

from evermind.storage import connect
from evermind.storage.journal import Journal


def test_forget_holds_writer_lock_during_check_and_delete(tmp_path):
    path = tmp_path / "run.db"
    with closing(connect(path)) as db, closing(connect(path)) as other:
        first, second = Journal(db), Journal(other)
        first.create("demo", {"request": {}}, "run")
        other.execute("PRAGMA busy_timeout=0")
        attempts = []

        def claim_before_delete(sql):
            if sql.startswith("DELETE FROM runs") and not attempts:
                try:
                    attempts.append(second.acquire("run"))
                except sqlite3.OperationalError as exc:
                    attempts.append(exc.sqlite_errorcode)

        db.set_trace_callback(claim_before_delete)
        try:
            assert first.forget("demo") == 1
        finally:
            db.set_trace_callback(None)
        assert attempts == [sqlite3.SQLITE_BUSY]
        assert not second.list("demo")


def test_cannot_forget_an_active_run_or_its_trace(tmp_path):
    path = tmp_path / "run.db"
    with closing(connect(path)) as db, closing(connect(path)) as other:
        first, second = Journal(db), Journal(other)
        first.create("demo", {"request": {}}, "run")
        owner = first.acquire("run")
        first.save("run", owner, {"request": {}}, "collect", {"node": "plan"})
        with pytest.raises(ValueError, match="请先取消"):
            second.forget("demo")
        assert first.trace("run") == [{"node": "plan"}]
        assert first.cancel("run")
        assert second.forget("demo") == 1
        assert not db.execute("SELECT 1 FROM milestones").fetchall()

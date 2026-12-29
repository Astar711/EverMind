"""Durable workflow boundaries. Persist references, never cache source bodies."""

import json
import sqlite3
import time
from datetime import date
from uuid import uuid4


class Journal:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(
              id TEXT PRIMARY KEY, session TEXT NOT NULL, day TEXT NOT NULL,
              status TEXT NOT NULL, stage TEXT NOT NULL, state TEXT NOT NULL,
              owner TEXT NOT NULL DEFAULT '', expires REAL NOT NULL DEFAULT 0
            );
            CREATE INDEX IF NOT EXISTS runs_by_session ON runs(session,status);
            CREATE UNIQUE INDEX IF NOT EXISTS runs_writer ON runs(session)
              WHERE status='running';
            CREATE TABLE IF NOT EXISTS run_charges(
              run_id TEXT PRIMARY KEY REFERENCES runs(id) ON DELETE CASCADE,
              reserved INTEGER NOT NULL CHECK(reserved>=0)
            );
            CREATE TABLE IF NOT EXISTS milestones(
              run_id TEXT REFERENCES runs(id) ON DELETE CASCADE,
              ordinal INTEGER NOT NULL, stage TEXT NOT NULL, details TEXT NOT NULL,
              PRIMARY KEY(run_id,ordinal)
            );
        """)

    def load(self, key):
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("没有这次运行")
        return dict(row) | {"state": json.loads(row["state"])}

    def create(self, session, initial, key=None):
        key = key or uuid4().hex
        with self.db:
            self.db.execute(
                "INSERT INTO runs(id,session,day,status,stage,state) "
                "VALUES(?,?,?,'ready','plan',?) ON CONFLICT(id) DO NOTHING",
                (key, session, date.today().isoformat(), json.dumps(initial, ensure_ascii=False)),
            )
        row = self.load(key)
        if row["session"] != session or row["state"]["request"] != initial["request"]:
            raise ValueError("同一请求编号不能用于不同任务")
        return row

    def acquire(self, key):
        token = uuid4().hex
        now = time.time()
        try:
            with self.db:
                self.db.execute(
                    "UPDATE runs SET status='paused',owner='' "
                    "WHERE status='running' AND expires<=?",
                    (now,),
                )
                changed = self.db.execute(
                    """UPDATE runs SET owner=?,status='running',expires=?
                    WHERE id=? AND status IN ('paused','ready','failed')""",
                    (token, now + 120, key),
                )
                if not changed.rowcount:
                    raise ValueError("任务已结束或正在执行")
        except sqlite3.IntegrityError as exc:
            raise ValueError("该会话正在运行另一个任务") from exc
        return token

    def save(self, key, token, state, stage, details, status="running"):
        with self.db:
            result = self.db.execute(
                """UPDATE runs SET state=?,stage=?,status=?,expires=?,owner=?
                WHERE id=? AND status='running' AND owner=? AND expires>?""",
                (
                    json.dumps(state, ensure_ascii=False),
                    stage,
                    status,
                    time.time() + 120,
                    token if status == "running" else "",
                    key,
                    token,
                    time.time(),
                ),
            )
            if not result.rowcount:
                raise ValueError("任务已取消或不再拥有该运行")
            self.db.execute(
                """INSERT INTO milestones SELECT ?,coalesce(max(ordinal),0)+1,?,?
                               FROM milestones WHERE run_id=?""",
                (key, details["node"], json.dumps(details, ensure_ascii=False), key),
            )

    def reserved(self, key):
        row = self.db.execute("SELECT reserved FROM run_charges WHERE run_id=?", (key,)).fetchone()
        if row:
            return row[0]
        # Pre-0.2 checkpoints have no ledger. Only committed tool starts can be recovered.
        # Once this run resumes, reserve() folds the prefix into its first durable charge.
        total = 0
        for entry in self.db.execute(
            "SELECT details FROM milestones WHERE run_id=? AND stage IN ('collect','review')",
            (key,),
        ):
            for role in json.loads(entry[0]).get("roles", []):
                if isinstance(role, dict):
                    count = role.get("trace", {}).get("started", 0)
                    if type(count) is int and count > 0:
                        total += count
        return total

    def reserve(self, key, token, slots):
        """Precharge the worst case. A killed node cannot get free retries by restarting."""
        if type(slots) is not int or slots <= 0:
            raise ValueError("无效的工具预算")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.load(key)
            if row["owner"] != token or row["status"] != "running" or row["expires"] <= time.time():
                raise ValueError("任务已取消或不再拥有该运行")
            total = self.reserved(key) + slots
            if total > row["state"]["request"].get("tool_budget", 20):
                raise ValueError("工具预算已耗尽，不能重做未提交步骤")
            self.db.execute(
                "INSERT INTO run_charges VALUES(?,?) ON CONFLICT(run_id) "
                "DO UPDATE SET reserved=excluded.reserved",
                (key, total),
            )
            return total

    def release(self, key, token):
        with self.db:
            self.db.execute(
                """UPDATE runs SET status='failed',owner='' WHERE id=? AND owner=?
                AND status='running'""",
                (key, token),
            )

    def cancel(self, key):
        with self.db:
            return bool(
                self.db.execute(
                    """UPDATE runs SET status='cancelled',owner=''
                WHERE id=? AND status NOT IN ('completed','cancelled')""",
                    (key,),
                ).rowcount
            )

    def forget(self, session):
        with self.db:
            # sqlite3 的隐式事务从写语句才开始。查询前锁定写入，防止查删之间抢占运行。
            if not self.db.in_transaction:
                self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute(
                "SELECT 1 FROM runs WHERE session=? AND status='running' AND expires>?",
                (session, time.time()),
            ).fetchone():
                raise ValueError("请先取消运行中的任务")
            return self.db.execute("DELETE FROM runs WHERE session=?", (session,)).rowcount

    def trace(self, key):
        self.load(key)
        return [
            json.loads(r[0])
            for r in self.db.execute(
                "SELECT details FROM milestones WHERE run_id=? ORDER BY ordinal", (key,)
            )
        ]

    def list(self, session=None, *, day=None, limit=100):
        return [
            dict(r)
            for r in self.db.execute(
                """
             SELECT id,session,day,status,stage FROM runs WHERE (? IS NULL OR session=?)
                AND (? IS NULL OR day=?) ORDER BY rowid DESC LIMIT ?""",
                (session, session, day, day, limit),
            )
        ]

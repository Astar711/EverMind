"""SQLite 定时任务和步骤检查点。宿主显式注册回调并驱动 tick。"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

__all__ = ["Job", "LeaseLost", "Scheduler"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runtime_jobs(
    job_id TEXT PRIMARY KEY, dedupe TEXT UNIQUE, name TEXT NOT NULL, payload TEXT NOT NULL,
    interval_minutes INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'scheduled',
    next_run REAL NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
    run_id TEXT, owner TEXT, lease_until REAL, last_run REAL,
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS runtime_due ON runtime_jobs(status,next_run);
CREATE TABLE IF NOT EXISTS runtime_steps(
    run_id TEXT NOT NULL, step TEXT NOT NULL, result TEXT NOT NULL,
    PRIMARY KEY(run_id,step)
);
"""


def _encode(value: object) -> str:
    if inspect.iscoroutine(value):
        value.close()
        raise TypeError("请使用同步作业步骤")
    data = json.dumps(
        value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    if len(data.encode()) > 1024 * 1024:
        raise ValueError("检查点或参数超过 1 MiB，请保存引用")
    return data


class LeaseLost(RuntimeError):
    """任务被取消、租约到期或已被另一个 worker 接管。"""


@dataclass(frozen=True)
class Job:
    job_id: str
    run_id: str
    name: str
    payload: dict
    _db: sqlite3.Connection
    _owner: str
    _clock: Callable[[], float]
    _lease: float

    def _renew(self):
        now = self._clock()
        changed = self._db.execute(
            """
            UPDATE runtime_jobs SET lease_until=?
            WHERE job_id=? AND owner=? AND lease_until>?
        """,
            (now + self._lease, self.job_id, self._owner, now),
        )
        if not changed.rowcount:
            raise LeaseLost("作业租约已失效")

    def heartbeat(self) -> None:
        """协作式续租。耗时工作应在到期前周期调用。"""
        with self._db:
            self._renew()

    def step(self, key: str, fn: Callable[[], object]) -> object:
        """恢复同一次运行内完成的步骤。未保存的副作用仍需按 run_id 与 key 幂等。"""
        if not key.strip() or len(key) > 200:
            raise ValueError("步骤名无效")
        self.heartbeat()
        saved = self._db.execute(
            """
            SELECT result FROM runtime_steps WHERE run_id=? AND step=?
        """,
            (self.run_id, key),
        ).fetchone()
        if saved:
            return json.loads(saved["result"])
        data = _encode(fn())
        with self._db:
            self._renew()
            self._db.execute("INSERT INTO runtime_steps VALUES(?,?,?)", (self.run_id, key, data))
        return json.loads(data)


class Scheduler:
    """每次 tick 至多执行每个到期作业一次，不补发休眠期间每个周期。"""

    def __init__(self, db: sqlite3.Connection, *, lease_seconds: int = 300, max_attempts: int = 3):
        if not 1 <= lease_seconds <= 86400 or not 1 <= max_attempts <= 30:
            raise ValueError("作业租约或重试次数超出范围")
        self.db = db
        self.lease = lease_seconds
        self.max_attempts = max_attempts
        self.db.executescript(_SCHEMA)

    def schedule(
        self,
        name: str,
        interval_minutes: int,
        payload: dict | None = None,
        *,
        key: str | None = None,
        start_at: datetime | None = None,
    ) -> str:
        """相同键只建立一个作业，零周期表示单次。显式键不可绑定不同参数。"""
        if not name.strip() or len(name) > 100 or not 0 <= interval_minutes <= 525600:
            raise ValueError("作业名或周期无效")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("作业参数应为对象")
        args = _encode(payload or {})
        dedupe = hashlib.sha256(
            _encode([name, key] if key is not None else [name, interval_minutes, args]).encode()
        ).hexdigest()
        when = start_at.timestamp() if start_at else time.time()
        with self.db:
            self.db.execute(
                """
                INSERT INTO runtime_jobs(job_id,dedupe,name,payload,interval_minutes,next_run)
                VALUES(?,?,?,?,?,?) ON CONFLICT(dedupe) DO NOTHING
            """,
                (uuid4().hex[:16], dedupe, name, args, interval_minutes, when),
            )
            row = self.db.execute("SELECT * FROM runtime_jobs WHERE dedupe=?", (dedupe,)).fetchone()
            if (row["interval_minutes"], row["payload"]) != (interval_minutes, args):
                raise ValueError("作业键已绑定其他配置")
        return row["job_id"]

    def jobs(self) -> list[dict]:
        rows = self.db.execute("""
            SELECT job_id,name,payload,interval_minutes,status,next_run,attempts,
                   run_id,last_run,lease_until,error FROM runtime_jobs ORDER BY next_run,job_id
        """)
        return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows]

    def cancel(self, job_id: str) -> bool:
        """阻止后续步骤。已开始的外部操作不在本地事务的回滚范围内。"""
        with self.db:
            row = self.db.execute(
                """
                UPDATE runtime_jobs SET status='cancelled',dedupe=NULL,owner=NULL,lease_until=NULL
                WHERE job_id=? AND status NOT IN ('cancelled','completed')
                RETURNING run_id
            """,
                (job_id,),
            ).fetchone()
            if row:
                self.db.execute("DELETE FROM runtime_steps WHERE run_id=?", (row["run_id"],))
        return bool(row)

    def resume(self, job_id: str, *, now: datetime | None = None) -> bool:
        """保留已提交的步骤并恢复耗尽重试额度的运行。"""
        with self.db:
            return bool(
                self.db.execute(
                    """
                UPDATE runtime_jobs SET status='retry',attempts=0,next_run=?
                WHERE job_id=? AND status='failed'
            """,
                    (now.timestamp() if now else time.time(), job_id),
                ).rowcount
            )

    def _claim(self, job_id: str, clock: Callable[[], float]) -> tuple[Job, sqlite3.Row] | None:
        now = clock()
        owner = uuid4().hex
        with self.db:
            # 领取是一次带条件的更新。其他 worker 即使早已读到同一候选，也无法重复领取。
            row = self.db.execute(
                """
                UPDATE runtime_jobs SET owner=?, lease_until=?, status='running',
                       run_id=coalesce(run_id,?), attempts=attempts+1
                WHERE job_id=? AND next_run<=?
                  AND (status IN ('scheduled','retry') OR
                       (status='running' AND lease_until<=?))
                RETURNING *
            """,
                (owner, now + self.lease, uuid4().hex, job_id, now, now),
            ).fetchone()
        if not row:
            return None
        return Job(
            job_id,
            row["run_id"],
            row["name"],
            json.loads(row["payload"]),
            self.db,
            owner,
            clock,
            self.lease,
        ), row

    def _finish(self, job: Job, row: sqlite3.Row, error: str) -> str:
        now = job._clock()
        interval = row["interval_minutes"] * 60
        state = "scheduled" if interval else "completed"
        next_run = now + interval
        if error:
            state = "retry" if row["attempts"] < self.max_attempts else "failed"
            next_run = now + min(3600, 15 * 2 ** (row["attempts"] - 1))
        with self.db:
            changed = self.db.execute(
                """
                UPDATE runtime_jobs SET owner=NULL, lease_until=NULL, status=?,next_run=?,
                       attempts=?,run_id=?,last_run=?,error=?
                WHERE job_id=? AND owner=? AND lease_until>?
            """,
                (
                    state,
                    next_run,
                    row["attempts"] if error else 0,
                    job.run_id if error else None,
                    now,
                    error,
                    job.job_id,
                    job._owner,
                    now,
                ),
            )
            if not changed.rowcount:
                return "lost"
            if not error:
                self.db.execute("DELETE FROM runtime_steps WHERE run_id=?", (job.run_id,))
        return state if error else "completed"

    def run_due(
        self,
        handlers: Mapping[str, Callable[[Job], object]],
        *,
        now: datetime | None = None,
        limit: int = 20,
    ) -> list[dict]:
        """同步执行白名单回调。now 只用于确定性测试，线上时钟按步骤重新读取。"""
        if not 1 <= limit <= 1000:
            raise ValueError("每批作业数量必须在 1 到 1000 之间")
        clock = now.timestamp if now is not None else time.time
        stamp = clock()
        due = self.db.execute(
            """
            SELECT job_id FROM runtime_jobs WHERE next_run<=?
              AND (status IN ('scheduled','retry') OR (status='running' AND lease_until<=?))
            ORDER BY next_run,job_id LIMIT ?
        """,
            (stamp, stamp, limit),
        ).fetchall()
        results = []
        for candidate in due:
            claimed = self._claim(candidate["job_id"], clock)
            if claimed is None:
                continue
            job, row = claimed
            result = None
            error = ""
            handler = handlers.get(job.name)
            if row["attempts"] > self.max_attempts:
                error = "lease_retry_limit"
            elif handler is None:
                error = "unregistered_job"
            else:
                try:
                    result = handler(job)
                    if inspect.iscoroutine(result):
                        result.close()
                        raise TypeError("请使用同步回调")
                except LeaseLost:
                    error = "lease_lost"
                except Exception:
                    # 真实异常可能带有参数、内容或凭据。
                    error = "handler_failed"
            status = self._finish(job, row, error)
            results.append(
                dict(
                    job_id=job.job_id,
                    run_id=job.run_id,
                    name=job.name,
                    status=status,
                    result=result if status == "completed" else None,
                    error="lease_lost" if status == "lost" else error,
                )
            )
        return results

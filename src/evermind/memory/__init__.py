"""Bitemporal, explicit preferences. No model output can write these records."""

from datetime import date
from sqlite3 import Connection

from .fields import calendar_day, text

BUILTINS = {"role": "岗位", "project": "项目", "goal": "目标", "focus": "重点", "detail": "详略"}


def _days(valid_on, known_on, as_of=None):
    if as_of is not None:
        if valid_on is not None or known_on is not None:
            raise ValueError("as_of 不能与两个时间轴混用")
        valid_on = known_on = as_of
    today = date.today().isoformat()
    return (
        calendar_day(valid_on) if valid_on is not None else today,
        calendar_day(known_on) if known_on is not None else today,
    )


class Memory:
    def __init__(self, db: Connection):
        self.db = db
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_memory (
                key TEXT NOT NULL, version INTEGER NOT NULL,
                value TEXT, restored_from INTEGER,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (key, version)
            )
        """)
        # Old databases need no rewrite. The original UTC timestamp remains authoritative.
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_periods (
                key TEXT NOT NULL, version INTEGER NOT NULL,
                effective TEXT, valid_until TEXT, reason TEXT NOT NULL,
                inferred_end INTEGER NOT NULL CHECK(inferred_end IN (0,1)),
                PRIMARY KEY(key,version),
                FOREIGN KEY(key,version) REFERENCES learn_memory(key,version) ON DELETE CASCADE,
                CHECK(valid_until IS NULL OR effective IS NULL OR effective<valid_until)
            )
        """)
        db.execute("""
            CREATE VIEW IF NOT EXISTS learn_memory_versions AS
            SELECT m.*,date(m.created_at,'localtime') AS day,
                coalesce(p.effective,date(m.created_at,'localtime')) AS valid_from,
                p.valid_until,coalesce(p.reason,'') AS reason,
                coalesce(p.inferred_end,0) AS inferred_end
            FROM learn_memory m LEFT JOIN learn_periods p USING(key,version)
        """)

    def lookup(self, key, *, valid_on=None, known_on=None, as_of=None, through_version=None):
        """Last version known by the requested day AND valid for the requested date."""
        valid, known = _days(valid_on, known_on, as_of)
        if through_version is not None and (
            type(through_version) is not int or not 0 <= through_version < 2**63
        ):
            raise ValueError("记忆版本无效")
        row = self.db.execute(
            """SELECT * FROM learn_memory_versions WHERE key=? AND day<=?
               AND valid_from<=? AND (valid_until IS NULL OR ?<valid_until)
               AND (? IS NULL OR version<=?) ORDER BY version DESC LIMIT 1""",
            (text(key, 80), known, valid, valid, through_version, through_version),
        ).fetchone()
        return dict(row) if row else None

    def get(
        self,
        key: str,
        default: str = "",
        *,
        as_of: str | None = None,
        valid_on=None,
        known_on=None,
        through_version=None,
    ) -> str:
        """as_of=D is the historical view on both axes. A tombstone shadows older values."""
        row = self.lookup(
            key, valid_on=valid_on, known_on=known_on, as_of=as_of, through_version=through_version
        )
        return row["value"] if row and row["value"] is not None else default

    def compare(self, key, day, *, known_on=None):
        """Contrast the original end-of-day view with a later correction for the same day."""
        valid, known = _days(day, known_on)
        if valid > known:
            raise ValueError("回看日不能早于所查日期")
        then = self.lookup(key, as_of=valid)
        revised = self.lookup(key, valid_on=valid, known_on=known)
        return dict(
            key=key,
            valid_on=valid,
            known_on=known,
            then=then,
            revised=revised,
            changed=(then and then["value"]) != (revised and revised["value"]),
        )

    def set(self, key: str, value: str, *, effective=None, until=None, reason="") -> dict:
        key, value = text(key, 80), text(value)
        if key == "detail" and value not in {"brief", "normal", "full"}:
            raise ValueError("detail 只支持 brief、normal 和 full")
        if key in BUILTINS:
            value = text(value, 120)
        return self._append(key, value, None, effective, until, reason)

    def rollback(self, key: str, version: int, *, effective=None, until=None, reason="") -> dict:
        """Append a new preference (0 = tombstone) without erasing the original record."""
        key = text(key, 80)
        if type(version) is not int or not 0 <= version < 2**63:
            raise ValueError("记忆版本无效")
        row = self.db.execute(
            "SELECT value FROM learn_memory WHERE key=? AND version=?", (key, version or 1)
        ).fetchone()
        if row is None:
            raise ValueError("找不到指定记忆版本")
        return self._append(
            key, row["value"] if version else None, version, effective, until, reason
        )

    def _append(self, key, value, restored, effective, until, reason):
        start = calendar_day(effective) if effective is not None else None
        end = calendar_day(until) if until is not None else None
        reason = text(reason, 240) if reason != "" else ""
        with self.db:
            if not self.db.in_transaction:
                self.db.execute("BEGIN IMMEDIATE")
            # Use the same clock reading for the implicit start and the recorded timestamp.
            now, today = self.db.execute(
                "SELECT CURRENT_TIMESTAMP,date('now','localtime')"
            ).fetchone()
            valid = start or today
            if end is not None and end <= valid:
                raise ValueError("截止日期不含当天，需晚于生效日期")
            if end is None:
                # A backfill must not silently overwrite an already scheduled later change.
                end = self.db.execute(
                    "SELECT MIN(valid_from) FROM learn_memory_versions "
                    "WHERE key=? AND valid_from>?",
                    (key, valid),
                ).fetchone()[0]
            version = self.db.execute(
                """INSERT INTO learn_memory(key,version,value,restored_from,created_at)
                   SELECT ?,COALESCE(MAX(version),0)+1,?,?,? FROM learn_memory WHERE key=?
                   RETURNING version""",
                (key, value, restored, now, key),
            ).fetchone()[0]
            self.db.execute(
                "INSERT INTO learn_periods VALUES(?,?,?,?,?,?)",
                (key, version, start, end, reason, int(until is None and end is not None)),
            )
            row = self.db.execute(
                "SELECT * FROM learn_memory_versions WHERE key=? AND version=?", (key, version)
            ).fetchone()
        return dict(row)

    def current(self, *, valid_on=None, known_on=None) -> list[dict]:
        valid, known = _days(valid_on, known_on)
        rows = self.db.execute(
            """
            SELECT m.* FROM learn_memory_versions AS m JOIN (
               SELECT key, MAX(version) AS version FROM learn_memory_versions
               WHERE day<=? AND valid_from<=? AND (valid_until IS NULL OR ?<valid_until)
               GROUP BY key
            ) USING (key,version) WHERE m.value IS NOT NULL ORDER BY key
        """,
            (known, valid, valid),
        )
        return [dict(row) for row in rows]

    def history(self, key: str | None = None, *, day: str | None = None) -> list[dict]:
        """History is filtered by registration day, including future plans and cancellations."""
        if day is not None:
            day = calendar_day(day)
        if key is not None:
            key = text(key, 80)
        rows = self.db.execute(
            """SELECT * FROM learn_memory_versions WHERE (? IS NULL OR key=?)
               AND (? IS NULL OR day=?) ORDER BY key,version""",
            (key, key, day, day),
        )
        return [dict(row) for row in rows]

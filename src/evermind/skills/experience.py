"""Versioned, revocable search experience. Store user-supplied terms and references only."""

import json
import re
import unicodedata
from contextlib import contextmanager

_TERM = re.compile(
    r"(?:(?:什么是|请解释|介绍一下|解释|定义|what is|explain)\s*)?"
    r"([a-z][a-z0-9_-]{1,23}|[\u4e00-\u9fff]{2,24}?)(?:\s*(?:是什么|的定义|的概念))?[?？。]?",
    re.I,
)
_ABBR = re.compile("[a-z][a-z0-9_-]{1,23}")


def term(question):
    match = _TERM.fullmatch(unicodedata.normalize("NFKC", question).strip().casefold())
    return match[1] if match else ""


def eligible(state):
    """Opt-in skills only affect unfiltered, local auto-mode concept lookups."""
    req = state["request"]
    return (
        req.get("mode") == "auto"
        and not any(req.get(k) for k in ("source", "since", "until", "deep", "skill"))
        and not state.get("needs")
        and state["question"] == state.get("verification_query", state["query"])
        and not state.get("failed_routes")
    )


def valid_alias(source, target):
    return bool(_ABBR.fullmatch(source) and re.fullmatch(r"[\u4e00-\u9fff]{2,24}", target))


def contains(target, quote):
    return target in unicodedata.normalize("NFKC", quote).casefold()


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS xp_proposals(
         id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT NOT NULL, target TEXT NOT NULL,
         miss TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
         fix TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
         proof TEXT NOT NULL REFERENCES kb_chunks(ref) ON DELETE CASCADE,
         created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(miss,fix,proof)
    )""",
    """CREATE TABLE IF NOT EXISTS xp_tests(
         proposal INTEGER PRIMARY KEY REFERENCES xp_proposals(id) ON DELETE CASCADE,
         positive TEXT NOT NULL REFERENCES kb_chunks(ref) ON DELETE CASCADE,
         negative TEXT NOT NULL REFERENCES kb_chunks(ref) ON DELETE CASCADE,
         passed INTEGER NOT NULL CHECK(passed IN (0,1)), scores TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS xp_events(
         id INTEGER PRIMARY KEY AUTOINCREMENT,
         proposal INTEGER NOT NULL REFERENCES xp_proposals(id) ON DELETE CASCADE,
         action TEXT NOT NULL, at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS xp_active(
         topic TEXT PRIMARY KEY, proposal INTEGER UNIQUE NOT NULL
         REFERENCES xp_tests(proposal) ON DELETE CASCADE,
         approval INTEGER UNIQUE NOT NULL REFERENCES xp_events(id) ON DELETE CASCADE
    )""",
)


class ExperienceStore:
    def __init__(self, db):
        self.db = db
        for sql in _SCHEMA:
            db.execute(sql)

    @contextmanager
    def edit(self):
        with self.db:
            if not self.db.in_transaction:
                self.db.execute("BEGIN IMMEDIATE")
            yield

    def event(self, version, action):
        return self.db.execute(
            "INSERT INTO xp_events(proposal,action) VALUES(?,?)", (version, action)
        ).lastrowid

    def history(self):
        return [dict(r) for r in self.db.execute("SELECT * FROM xp_events ORDER BY id")]

    def list(self):
        records = []
        for row in self.db.execute("""
          SELECT p.*, t.positive,t.negative,t.passed,t.scores,a.approval
          FROM xp_proposals p LEFT JOIN xp_tests t ON p.id=t.proposal
          LEFT JOIN xp_active a ON a.proposal=p.id ORDER BY p.id DESC
        """):
            records.append(
                dict(row)
                | dict(
                    active=bool(row["approval"]),
                    passed=bool(row["passed"]),
                    scores=json.loads(row["scores"]) if row["scores"] else None,
                )
            )
        return records

    def show(self, version):
        if type(version) is not int or not 0 < version < 2**63:
            raise ValueError("经验版本无效")
        for row in self.list():
            if row["id"] == version:
                return row
        raise ValueError("经验不存在或训练依据已撤回")

    def lookup(self, topic):
        row = self.db.execute(
            """
            SELECT p.id,p.target,a.approval FROM xp_active a
            JOIN xp_proposals p ON p.id=a.proposal AND p.topic=a.topic
            JOIN xp_tests t ON p.id=t.proposal
            WHERE p.topic=? AND t.passed=1""",
            (topic,),
        ).fetchone()
        if row and valid_alias(topic, row["target"]):
            return dict(row)
        return None

    def change(self, version, action, *, confirmed=False, session=None):
        """Approval is an explicit user decision. A rollback can only reuse a proven revision."""
        if confirmed is not True:
            raise ValueError("请先审阅经验的来源、测试及影响，再明确确认")
        if action not in ("enable", "disable", "rollback", "remove"):
            raise ValueError("请选择 enable / disable / rollback / remove")
        with self.edit():
            row = self.show(version)
            if session is not None:
                conflict = self.db.execute(
                    """SELECT 1 FROM xp_proposals p
                    JOIN runs r ON p.miss=r.id WHERE p.topic=? AND r.session<>?
                    AND (p.id=? OR p.id IN (SELECT proposal FROM xp_active)
                         OR (?='rollback' AND p.id IN (SELECT proposal FROM xp_events
                           WHERE action IN ('enable','rollback'))))""",
                    (row["topic"], session, version, action),
                ).fetchone()
                if conflict:
                    raise ValueError("该术语涉及其他会话的授权，需在本地命令行管理")
            if action == "remove":
                self.db.execute("DELETE FROM xp_proposals WHERE id=?", (version,))
                return dict(removed=version)
            if action == "enable":
                if row["active"]:
                    return row
                if not row["passed"] or not valid_alias(row["topic"], row["target"]):
                    raise ValueError("经验必须通过独立正反例测试")
            else:
                if not row["active"]:
                    raise ValueError("只能停用或回滚当前启用的版本")
                if action == "rollback":
                    last = self.db.execute(
                        """
                        SELECT e.proposal FROM xp_events e
                        JOIN xp_proposals p ON p.id=e.proposal
                        JOIN xp_tests t ON t.proposal=e.proposal
                        WHERE p.topic=? AND e.action IN ('enable','rollback')
                          AND e.proposal<>? AND t.passed=1 ORDER BY e.id DESC LIMIT 1
                    """,
                        (row["topic"], version),
                    ).fetchone()
                    if last:
                        version = last["proposal"]
                    else:
                        action = "disable"
            self.db.execute("DELETE FROM xp_active WHERE topic=?", (row["topic"],))
            event = self.event(version, action)
            if action != "disable":
                self.db.execute(
                    "INSERT INTO xp_active VALUES(?,?,?)", (row["topic"], version, event)
                )
            return self.show(version)

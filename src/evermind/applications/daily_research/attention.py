"""Local interruption policy. The default shadow records suggestions without changing delivery."""

import re
from dataclasses import dataclass
from datetime import date, datetime

from evermind.applications.project_management import Projects
from evermind.memory import Memory

ACTIONS = ("now", "digest", "quiet")
LABELS = {"now": "及时提醒", "digest": "收入日报", "quiet": "只供检索"}
_DATES = r"(\d{4}(?:-\d{1,2}-\d{1,2}|年\d{1,2}月\d{1,2}日?))"
_DEADLINE = r"(?:申请截止|报名截止|截止日期|截止时间|截止|deadline|applications? close|apply by)"
_DATE_BEFORE = re.compile(_DATES + r"\s*(?:前)?\s*" + _DEADLINE, re.I)
_DATE_AFTER = re.compile(
    _DEADLINE + r"(?:(?:为|到|至|于|日|时间|日期)|[\s:：]){0,10}" + _DATES + r"(?!\d)", re.I
)
_JOB = re.compile(r"岗位|招聘|求职|校招|实习|\bjobs?\b|career", re.I)
_IMPORTANT = re.compile(r"breaking change|security advisory|重大更新|停止维护|高危漏洞", re.I)
_SKIP = {
    "岗位",
    "开发",
    "学习",
    "工程师",
    "项目",
    "技术",
    "今天",
    "开发工程师",
    "练习",
    "复习",
    "the",
    "and",
}


def deadline(text):
    """A publication date or a stray ISO date is not a closing date."""
    tokens = set(_DATE_BEFORE.findall(text) + _DATE_AFTER.findall(text))
    dates = set()
    for match in tokens:
        try:
            dates.add(date(*[int(n) for n in re.findall(r"\d+", match)]))
        except ValueError:
            return None
    return dates.pop() if len(dates) == 1 else None


def interests(texts):
    return frozenset(
        token
        for raw in texts
        for token in re.findall(r"[a-z][a-z0-9_+-]{1,39}|[\u4e00-\u9fff]{2,24}", raw.casefold())
        if token not in _SKIP
    )


@dataclass(frozen=True)
class Advice:
    action: str
    why: str
    deadline: str = ""


def decide(*, category, text, hit, explicit, signals, day, visible_day, updated):
    """An untrusted entry can never create an urgent alert without a subscribed keyword."""
    current = date.fromisoformat(day)
    text = text.casefold()
    related = any(word in text for word in signals)
    if hit and _IMPORTANT.search(text):
        return Advice("now", "关注关键词与重要变更同时命中")
    if _JOB.search(category):
        due = deadline(text)
        if due:
            end = due.isoformat()
            if due < current:
                return Advice("quiet", "岗位日期已过", end)
            if hit and explicit and (due - current).days <= 2:
                if visible_day > end:
                    return Advice("digest", "静默结束时已超过截止日", end)
                return Advice("now", "关注岗位在两天内截止", end)
            if hit or related:
                return Advice("digest", "岗位相关，暂未进入提醒窗口", end)
        if hit or related:
            return Advice("digest", "岗位相关，缺少唯一可核对的截止日")
    if hit and updated:
        return Advice("digest", "关注内容有修订，合并到日报")
    if hit:
        return Advice("digest", "命中关键词，未见紧急信号")
    if related:
        return Advice("digest", "关联已登记的学习方向或待处理任务")
    return Advice("quiet", "未命中关键词或当前关注方向")


_SCHEMA = """
CREATE TABLE IF NOT EXISTS feed_profile(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    mode TEXT NOT NULL CHECK(mode IN ('shadow','apply')), epoch INTEGER NOT NULL
);
INSERT OR IGNORE INTO feed_profile VALUES(1,'shadow',1);
CREATE TABLE IF NOT EXISTS feed_actions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ref TEXT NOT NULL REFERENCES feed_entries(ref) ON DELETE CASCADE,
    decided_on TEXT NOT NULL, mode TEXT NOT NULL, epoch INTEGER NOT NULL, scope TEXT NOT NULL,
    advice TEXT NOT NULL, why TEXT NOT NULL, deadline TEXT NOT NULL,
    actual TEXT NOT NULL, expected TEXT, marked TEXT, UNIQUE(ref,decided_on)
);
CREATE INDEX IF NOT EXISTS feed_actions_by_ref ON feed_actions(ref,id DESC);
CREATE VIEW IF NOT EXISTS feed_delivery AS
    SELECT a.* FROM feed_actions a WHERE a.id=(
        SELECT max(id) FROM feed_actions WHERE ref=a.ref
    );
"""


class Attention:
    def __init__(self, db):
        self.db = db
        db.executescript(_SCHEMA)
        self.memory = Memory(db)
        self.projects = Projects(db)

    def profile(self, day):
        # Never copy personal strings into feeds, outgoing requests, or audit rows.
        values = [self.memory.get(k, as_of=day) for k in ("goal", "focus", "role", "project")]
        for task in self.projects.reminders(day):
            values.extend([task["title"], task["project"]])
        mode, epoch = self.db.execute("SELECT mode,epoch FROM feed_profile").fetchone()
        return dict(signals=interests(values), mode=mode, epoch=epoch, day=day)

    def record(self, ref, source, body, reason, change, visible, profile, scope, *, repeat=False):
        """Caller owns the feed transaction, including the deduplicated inbox entry."""
        day, mode, epoch = profile["day"], profile["mode"], profile["epoch"]
        if repeat:
            prior = self.db.execute("SELECT * FROM feed_delivery WHERE ref=?", (ref,)).fetchone()
            if (
                not prior
                or mode != "apply"
                or prior["epoch"] != epoch
                or prior["scope"] != scope
                or prior["actual"] != "digest"
                or not prior["deadline"]
                or prior["decided_on"] >= day
                or not reason
            ):
                return None
        advice = decide(
            category=source["category"],
            text=body,
            hit=bool(reason),
            explicit=bool(source["keywords"]),
            signals=profile["signals"],
            day=day,
            visible_day=datetime.fromtimestamp(visible).date().isoformat(),
            updated=change == "updated",
        )
        if repeat and advice.action != "now":
            return None
        actual = advice.action if mode == "apply" else "now" if reason else "digest"
        if actual == "now" and not reason:
            raise ValueError("未命中订阅关键词，不得投递")
        self.db.execute(
            """INSERT INTO feed_actions(ref,decided_on,mode,epoch,scope,advice,why,
            deadline,actual) VALUES(?,?,?,?,?,?,?,?,?)""",
            (ref, day, mode, epoch, scope, advice.action, advice.why, advice.deadline, actual),
        )
        return actual

    def sample(self, limit=9):
        """Round-robin across action groups. Include unnotified items and prefer unlabelled ones."""
        if type(limit) is not int or not 1 <= limit <= 90:
            raise ValueError("抽样数量应为 1–90")
        rows = self.db.execute(
            """
            WITH chosen AS (
              SELECT a.id,a.ref,a.decided_on,a.mode,a.advice,a.why,a.deadline,
                a.actual,a.expected,e.title,e.reason,s.category,
                row_number() OVER (PARTITION BY e.digest ORDER BY
                  CASE a.advice WHEN 'now' THEN 0 WHEN 'digest' THEN 1 ELSE 2 END,a.id) AS rank
              FROM feed_delivery a JOIN feed_entries e USING(ref)
              JOIN feed_sources s USING(source_id)
            ), sample AS (
              SELECT *,row_number() OVER (PARTITION BY advice
                ORDER BY expected IS NOT NULL,id DESC) AS turn FROM chosen WHERE rank=1
            )
            SELECT * FROM sample ORDER BY turn,expected IS NOT NULL,id DESC LIMIT ?
        """,
            (limit,),
        )
        return [{k: v for k, v in dict(r).items() if k not in ("rank", "turn")} for r in rows]

    def stats(self):
        mode, epoch = self.db.execute("SELECT mode,epoch FROM feed_profile").fetchone()
        rows = self.db.execute("""
            SELECT * FROM (
                SELECT a.advice,a.expected,e.reason,
                    row_number() OVER (PARTITION BY e.digest ORDER BY a.marked DESC,a.id DESC) AS n
                FROM feed_actions a JOIN feed_entries e USING(ref) WHERE a.expected IS NOT NULL
            ) WHERE n=1
        """).fetchall()
        labelled = len(rows)
        matched = sum(r["advice"] == r["expected"] for r in rows)
        base = sum(("now" if r["reason"] else "digest") == r["expected"] for r in rows)
        missed = sum(r["expected"] == "now" and r["advice"] != "now" for r in rows)
        interrupted = sum(r["expected"] != "now" and r["advice"] == "now" for r in rows)
        urgent = sum(r["expected"] == r["advice"] == "now" for r in rows)
        saved = sum(
            bool(r["reason"]) and r["advice"] != "now" and r["expected"] == r["advice"]
            for r in rows
        )
        eligible = bool(urgent and saved and not missed and matched >= base)
        return dict(
            mode=mode,
            epoch=epoch,
            labelled=labelled,
            matched=matched,
            baseline=base,
            missed=missed,
            unnecessary=interrupted,
            urgent=urgent,
            saved=saved,
            eligible=eligible,
            sampled={a: sum(r["advice"] == a for r in rows) for a in ACTIONS},
        )

    def fallback(self):
        """Called inside the same transaction as withdrawal or changed feedback."""
        state = self.stats()
        if state["mode"] == "apply" and not state["eligible"]:
            self.db.execute("UPDATE feed_profile SET mode='shadow',epoch=epoch+1")

    def label(self, decision, expected):
        if (
            type(decision) is not int
            or not 0 < decision < 2**63
            or expected not in (*ACTIONS, "clear")
        ):
            raise ValueError("请选择有效记录，并标注 now、digest、quiet 或 clear")
        with self.db:
            result = self.db.execute(
                """UPDATE feed_actions SET expected=?,marked=strftime(
                '%Y-%m-%d %H:%M:%f','now') WHERE id=?""",
                (None if expected == "clear" else expected, decision),
            )
            if not result.rowcount:
                raise ValueError("找不到该条决策，可能已取消订阅")
            self.fallback()
        return self.stats()

    def configure(self, mode, *, confirmed=False):
        if mode not in ("apply", "shadow") or confirmed is not True:
            raise ValueError("请明确确认使用 shadow 对照或 apply 应用策略")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            state = self.stats()
            if mode == "apply" and not state["eligible"]:
                raise ValueError("请先核对急件与降级项，确保无漏报且命中数不低于原策略")
            self.db.execute(
                "UPDATE feed_profile SET mode=?,epoch=epoch+1 WHERE mode<>?", (mode, mode)
            )
        return self.stats()

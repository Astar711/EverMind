"""公开订阅与本地收件箱。内容仅用作不可信证据，不会自行发起操作。"""

import hashlib
import heapq
import http.client
import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from .attention import Attention
from .sources import Entry, SourceError, normalize_source, parse, read_source

__all__ = ["Monitor"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS feed_sources(
    source_id TEXT PRIMARY KEY, source TEXT NOT NULL UNIQUE, category TEXT NOT NULL,
    keywords TEXT NOT NULL, interval_minutes INTEGER NOT NULL,
    next_poll REAL NOT NULL DEFAULT 0, last_error TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS feed_entries(
    seq INTEGER PRIMARY KEY, ref TEXT NOT NULL UNIQUE,
    source_id TEXT NOT NULL REFERENCES feed_sources ON DELETE CASCADE,
    item_key TEXT NOT NULL, digest TEXT NOT NULL,
    title TEXT NOT NULL, url TEXT NOT NULL, summary TEXT NOT NULL, published TEXT NOT NULL,
    day TEXT NOT NULL, change TEXT NOT NULL, reason TEXT NOT NULL,
    UNIQUE(source_id, digest)
);
CREATE INDEX IF NOT EXISTS feed_by_item ON feed_entries(item_key,seq);
CREATE INDEX IF NOT EXISTS feed_by_day ON feed_entries(day);
CREATE INDEX IF NOT EXISTS feed_by_digest ON feed_entries(digest);
CREATE TABLE IF NOT EXISTS feed_alerts(
    alert_id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
    visible_after REAL NOT NULL, read INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feed_quiet(
    id INTEGER PRIMARY KEY CHECK(id=1), start_hour INTEGER NOT NULL, end_hour INTEGER NOT NULL
);
INSERT OR IGNORE INTO feed_quiet VALUES(1,22,8);
"""

_DEFAULT_KEYWORDS = "breaking change,security advisory,重大更新,停止维护,高危漏洞"


def _now(value: datetime | None) -> datetime:
    return datetime.fromtimestamp(value.timestamp()) if value is not None else datetime.now()


def _not_before(current: datetime, start: int, end: int) -> float:
    if start == end or (current.hour - start) % 24 >= (end - start) % 24:
        return current.timestamp()
    next_day = int(current.hour >= end)
    return (
        current.replace(hour=end, minute=0, second=0, microsecond=0) + timedelta(days=next_day)
    ).timestamp()


def _hash(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def _tokens(text: str) -> set[str]:
    terms = set(re.findall(r"[a-z0-9][a-z0-9.+#_-]*", text.casefold()))
    for word in re.findall(r"[\u3400-\u9fff]+", text):
        if len(word) == 1:
            terms.add(word)
        else:
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
    return terms


def _view(row: sqlite3.Row) -> dict:
    # 展示题名和正文。订阅地址可能带访问参数，只返回脱去查询串的来源。
    result = dict(row)
    source = result["source"]
    label = source.split("?", 1)[0] if "://" in source else Path(source).name
    result.update(
        source=label,
        locator=result["url"] or result["ref"],
        text="\n".join(filter(None, [result["title"], result["summary"]])),
        kind="public",
        role="publisher",
    )
    for key in ("digest", "item_key", "seq", "n"):
        result.pop(key, None)
    return result


class Monitor:
    """显式订阅的源独立失败，条目和待展示提醒在同一事务中提交。"""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.db.executescript(_SCHEMA)
        self.attention = Attention(db)
        self.db.execute("""CREATE VIEW IF NOT EXISTS feed_urgent AS
            SELECT e.* FROM feed_entries e LEFT JOIN feed_delivery a USING(ref)
            WHERE e.reason<>'' AND (a.actual='now' OR a.id IS NULL)""")

    def subscribe(
        self, source: str, category: str, *, keywords: str = "", interval_minutes: int = 60
    ) -> str:
        """分类与关键词由用户指定。相同源再次订阅时更新配置，保留历史。"""
        if not 1 <= interval_minutes <= 525600 or not 0 < len(category.strip()) <= 64:
            raise ValueError("类别应为 1 至 64 字，周期应为 1 至 525600 分钟")
        if len(keywords) > 2048:
            raise ValueError("订阅关键词过长")
        source = normalize_source(str(source))
        with self.db:
            row = self.db.execute(
                """
                INSERT INTO feed_sources(source_id,source,category,keywords,interval_minutes)
                VALUES(?,?,?,?,?)
                ON CONFLICT(source) DO UPDATE SET category=excluded.category,
                  keywords=excluded.keywords,interval_minutes=excluded.interval_minutes,next_poll=0
                RETURNING source_id
            """,
                (uuid4().hex[:16], source, category.strip(), keywords.strip(), interval_minutes),
            ).fetchone()
        return row["source_id"]

    def subscriptions(self) -> list[dict]:
        """本机管理界面仅展示用户选择的订阅和状态，隐藏 URL 查询串。"""
        return [
            {**dict(row), "source": row["source"].split("?", 1)[0]}
            for row in self.db.execute("SELECT * FROM feed_sources ORDER BY rowid")
        ]

    def unsubscribe(self, source_id: str) -> bool:
        """撤销订阅并清理该来源的所有版本和不再有效的提醒。"""
        with self.db:
            changed = self.db.execute(
                "DELETE FROM feed_sources WHERE source_id=?", (source_id,)
            ).rowcount
            self.db.execute("""
                DELETE FROM feed_alerts WHERE NOT EXISTS(
                    SELECT 1 FROM feed_urgent e WHERE e.digest=feed_alerts.digest
                )
            """)
            self.attention.fallback()
        return bool(changed)

    def set_quiet(self, start: int = 22, end: int = 8) -> None:
        """本地小时的半开静默区间。仅影响新到的提醒，首尾相同表示关闭。"""
        if not all(isinstance(n, int) and 0 <= n <= 23 for n in (start, end)):
            raise ValueError("静默时段应为 0 到 23 的小时数")
        with self.db:
            self.db.execute("UPDATE feed_quiet SET start_hour=?,end_hour=?", (start, end))

    def _record(
        self,
        source: sqlite3.Row,
        item: Entry,
        profile: dict,
        visible: float,
        counts: dict,
        repeats: set,
    ) -> None:
        sid = source["source_id"]
        key = item.url or _hash(sid, item.item_id or item.title.casefold())
        digest = _hash(key, item.title, item.summary)
        previous = self.db.execute(
            """
            SELECT 1 FROM feed_entries WHERE source_id=? AND item_key=? LIMIT 1
        """,
            (sid, key),
        ).fetchone()
        change = "updated" if previous else "new"
        keywords = re.split("[,，]", source["keywords"] or _DEFAULT_KEYWORDS)
        text = (item.title + " " + item.summary).casefold()
        hits = [k.strip() for k in keywords if k.strip() and k.strip().casefold() in text]
        reason = ("命中关键词 " + "、".join(hits[:5])) if hits else ""
        ref = "news-" + uuid4().hex[:16]
        saved = self.db.execute(
            """
            INSERT INTO feed_entries(ref,source_id,item_key,digest,title,url,summary,published,
                                     day,change,reason) VALUES(?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(source_id,digest) DO NOTHING
        """,
            (
                ref,
                sid,
                key,
                digest,
                item.title,
                item.url,
                item.summary,
                item.published,
                profile["day"],
                change,
                reason,
            ),
        )
        if saved.rowcount == 0:
            if profile["mode"] == "apply" and reason:
                repeats.add(digest)
            return
        counts[change] += 1
        self._deliver(source, ref, digest, text, reason, change, visible, counts, profile)

    def _deliver(
        self, source, ref, digest, body, reason, change, visible, counts, profile, *, repeat=False
    ):
        destination = self.attention.record(
            ref,
            source,
            body,
            reason,
            change,
            visible,
            profile,
            _hash(source["category"], source["keywords"]),
            repeat=repeat,
        )
        if destination == "now":
            alert = self.db.execute(
                """
                INSERT INTO feed_alerts(alert_id,digest,visible_after) VALUES(?,?,?)
                ON CONFLICT(digest) DO NOTHING
            """,
                (uuid4().hex[:16], digest, visible),
            )
            counts["alerts"] += alert.rowcount

    def poll(
        self, source_id: str | None = None, *, due_only: bool = False, now: datetime | None = None
    ) -> list[dict]:
        """每个源每批最多 500 条。获取和解析均在事务外，错误源不影响其他源。"""
        current = _now(now)
        rows = self.db.execute(
            """
            SELECT * FROM feed_sources WHERE (? IS NULL OR source_id=?)
            AND (?=0 OR next_poll<=?) ORDER BY rowid
        """,
            (source_id, source_id, due_only, current.timestamp()),
        ).fetchall()
        results = []
        for source in rows:
            sid = source["source_id"]
            result = {"source_id": sid, "new": 0, "updated": 0, "alerts": 0, "error": ""}
            try:
                items = parse(read_source(source["source"]))
            except SourceError as exc:
                result["error"] = str(exc)
            except (OSError, http.client.HTTPException, UnicodeError, ValueError, RuntimeError):
                result["error"] = "获取订阅源失败，请检查授权、格式或网络"
            with self.db:
                # 获取期间撤销或改变订阅时，丢弃旧结果。写锁与版本去重保护并发提交。
                valid = self.db.execute(
                    """
                    UPDATE feed_sources SET next_poll=?,last_error=?
                    WHERE source_id=? AND keywords=? AND category=? AND interval_minutes=?
                """,
                    (
                        current.timestamp() + source["interval_minutes"] * 60,
                        result["error"],
                        sid,
                        source["keywords"],
                        source["category"],
                        source["interval_minutes"],
                    ),
                )
                if not valid.rowcount:
                    result["error"] = "订阅已变更或撤销"
                if not result["error"]:
                    hours = self.db.execute("SELECT start_hour,end_hour FROM feed_quiet").fetchone()
                    visible = _not_before(current, *hours)
                    profile = self.attention.profile(current.date().isoformat())
                    repeats = set()
                    for item in items:
                        self._record(source, item, profile, visible, result, repeats)
                    # A closing date may enter the alert window without any content change.
                    # Check after processing new versions so obsolete announcements stay quiet.
                    for digest in sorted(repeats):
                        row = self.db.execute(
                            """SELECT * FROM feed_entries e
                            WHERE e.source_id=? AND e.digest=? AND e.seq=(
                                SELECT max(seq) FROM feed_entries
                                WHERE source_id=e.source_id AND item_key=e.item_key)""",
                            (sid, digest),
                        ).fetchone()
                        if row:
                            self._deliver(
                                source,
                                row["ref"],
                                digest,
                                row["title"] + " " + row["summary"],
                                row["reason"],
                                row["change"],
                                visible,
                                result,
                                profile,
                                repeat=True,
                            )
            results.append(result)
        return results

    def inbox(self, *, unread_only: bool = False, now: datetime | None = None) -> list[dict]:
        """只展示已进入通知窗口的提醒。打开收件箱不隐式标记已读。"""
        return [
            _view(row)
            for row in self.db.execute(
                """
            SELECT e.*,s.source,s.category,a.alert_id,a.read FROM feed_alerts a
            JOIN feed_entries e ON e.seq=(
                SELECT min(seq) FROM feed_urgent WHERE digest=a.digest
            ) JOIN feed_sources s USING(source_id)
            WHERE a.visible_after<=? AND (?=0 OR a.read=0)
            ORDER BY e.seq DESC
        """,
                (_now(now).timestamp(), unread_only),
            )
        ]

    def mark_read(self, alert_id: str) -> bool:
        with self.db:
            return bool(
                self.db.execute(
                    "UPDATE feed_alerts SET read=1 WHERE alert_id=?", (alert_id,)
                ).rowcount
            )

    def report(self, day: str | None = None, *, include_quiet=False) -> str:
        day = date.fromisoformat(day).isoformat() if day else date.today().isoformat()
        groups = {}
        for row in self.db.execute(
            """
            SELECT e.*,s.source,s.category FROM feed_entries e JOIN feed_sources s USING(source_id)
            LEFT JOIN feed_delivery a ON a.ref=e.ref
            WHERE e.day=? AND (? OR coalesce(a.actual,'digest')!='quiet') ORDER BY e.seq
        """,
            (day, include_quiet),
        ):
            groups.setdefault(row["digest"], []).append(_view(row))
        lines = [f"# 每日调研 · {day}（本地发现日）"]
        if not groups:
            lines.append("当天没有记录到新条目或更新。")
        for items in groups.values():
            item = items[0]
            reason = next((i["reason"] for i in items if i["reason"]), "普通摘要")
            origins = "、".join(dict.fromkeys(f"{i['category']} · {i['source']}" for i in items))
            change = "更新" if item["change"] == "updated" else "新增"
            lines.extend(
                [
                    "",
                    f"## {change} · {item['title']}",
                    reason,
                    item["summary"][:400],
                    f"来源 {origins} · {item['locator']} · [{item['ref']}]",
                ]
            )
        return "\n".join(lines)

    def get(self, ref: str) -> dict | None:
        row = self.db.execute(
            """
            SELECT e.*,s.source,s.category FROM feed_entries e JOIN feed_sources s USING(source_id)
            WHERE ref=?
        """,
            (ref,),
        ).fetchone()
        return _view(row) if row else None

    def search(self, query: str, limit: int = 6) -> list[dict]:
        """只查已入库的最新公开版本，查询内容不会被拼入 URL。"""
        query = query.casefold().strip()
        if not query or limit < 1:
            return []
        terms = _tokens(query)

        def matches():
            for row in self.db.execute("""
                SELECT e.*,s.source,s.category FROM feed_entries e
                JOIN feed_sources s USING(source_id)
                JOIN (SELECT max(seq) AS seq FROM feed_entries GROUP BY item_key) USING(seq)
            """):
                text = " ".join((row["title"], row["summary"], row["category"])).casefold()
                score = len(terms & _tokens(text)) + 3 * (query in text)
                if score:
                    yield score, row["seq"], _view(row)

        return [item for _, _, item in heapq.nlargest(min(100, limit), matches())]

"""SQLite is the commit boundary for live citations, FTS entries and extracted facts."""

import hashlib
import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

from evermind.connectors import Document, chat_document, discover, git_document, read_document

from . import claims, retrieval

_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS kb_sources (
        source_id TEXT PRIMARY KEY, source TEXT NOT NULL UNIQUE, title TEXT NOT NULL,
        kind TEXT NOT NULL, version INTEGER NOT NULL, digest TEXT NOT NULL, count INTEGER NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS kb_members (
        owner TEXT NOT NULL,source_id TEXT NOT NULL REFERENCES kb_sources ON DELETE CASCADE,
        PRIMARY KEY(owner,source_id)
    )""",
    """CREATE TABLE IF NOT EXISTS kb_chunks (
        id INTEGER PRIMARY KEY,ref TEXT NOT NULL UNIQUE,
        source_id TEXT NOT NULL REFERENCES kb_sources ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,locator TEXT NOT NULL,day TEXT NOT NULL,text TEXT NOT NULL,
        role TEXT NOT NULL,topic TEXT NOT NULL,UNIQUE(source_id,ordinal)
    )""",
    "CREATE INDEX IF NOT EXISTS kb_dates ON kb_chunks(day)",
    """CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts
        USING fts5(words, concepts,tokenize='unicode61 remove_diacritics 0')""",
    """CREATE TRIGGER IF NOT EXISTS kb_delete AFTER DELETE ON kb_chunks
       BEGIN DELETE FROM kb_fts WHERE rowid = OLD.id; END""",
    """CREATE TABLE IF NOT EXISTS kb_assertions (
        ref TEXT NOT NULL REFERENCES kb_chunks(ref) ON DELETE CASCADE,
        id TEXT NOT NULL,slot TEXT NOT NULL,subject TEXT NOT NULL,predicate TEXT NOT NULL,
        value TEXT NOT NULL,scope TEXT NOT NULL,PRIMARY KEY(ref,id)
    )""",
    """CREATE TABLE IF NOT EXISTS kb_history (
        source_id TEXT NOT NULL REFERENCES kb_sources ON DELETE CASCADE,
        version INTEGER NOT NULL, recorded TEXT DEFAULT CURRENT_TIMESTAMP, count INTEGER NOT NULL,
        added TEXT NOT NULL, withdrawn TEXT NOT NULL,PRIMARY KEY(source_id,version)
    )""",
)
_METADATA = "source_id,source,title,kind,version,count"


def _day(value: str | None) -> str | None:
    return date.fromisoformat(value).isoformat() if value is not None else None


def _fingerprint(document: Document) -> str:
    digest = hashlib.sha256()
    for part in document.segments:
        digest.update(
            json.dumps(
                [part.locator, part.day, part.role, part.text],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode()
        )
    return digest.hexdigest()


@contextmanager
def _write(db: sqlite3.Connection) -> Iterator[None]:
    # Keep outer application transactions intact; never commit an unrelated operation.
    if db.in_transaction:
        db.execute("SAVEPOINT kb_import")
        try:
            yield
        except BaseException:
            db.execute("ROLLBACK TO kb_import")
            raise
        finally:
            db.execute("RELEASE kb_import")
    else:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield


class Knowledge:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        if not self.db.execute("PRAGMA foreign_keys").fetchone()[0]:
            raise ValueError("知识库依赖外键，请使用 evermind.storage.connect")
        with _write(self.db):
            for ddl in _SCHEMA:
                self.db.execute(ddl)

    def _put(self, doc: Document, owner: str) -> dict:
        digest = _fingerprint(doc)
        row = self.db.execute("SELECT * FROM kb_sources WHERE source=?", (doc.source,)).fetchone()
        sid = row["source_id"] if row else "s" + uuid4().hex[:16]
        changed = row is None or row["digest"] != digest
        if changed:
            version = row["version"] + 1 if row else 1
            self.db.execute(
                """INSERT INTO kb_sources VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(source_id) DO UPDATE SET title=excluded.title,
                     version=excluded.version,digest=excluded.digest,count=excluded.count""",
                (sid, doc.source, doc.title, doc.kind, version, digest, len(doc.segments)),
            )
            old = {
                r[0]
                for r in self.db.execute(
                    """SELECT a.id FROM kb_assertions a JOIN kb_chunks c USING(ref)
                   WHERE c.source_id=?""",
                    (sid,),
                )
            }
            self.db.execute("DELETE FROM kb_chunks WHERE source_id=?", (sid,))
            current = self._index(doc, sid, version)
            self.db.execute(
                """INSERT INTO kb_history(source_id,version,count,added,withdrawn)
                   VALUES (?,?,?,?,?)""",
                (
                    sid,
                    version,
                    len(doc.segments),
                    json.dumps(sorted(current - old)),
                    json.dumps(sorted(old - current)),
                ),
            )
        self.db.execute("INSERT OR IGNORE INTO kb_members VALUES (?,?)", (owner, sid))
        metadata = self.db.execute(
            f"SELECT {_METADATA} FROM kb_sources WHERE source_id=?", (sid,)
        ).fetchone()
        result = dict(metadata)
        result["status"] = "created" if row is None else ("updated" if changed else "unchanged")
        return result

    def _index(self, doc: Document, sid: str, version: int) -> set[str]:
        current = set()
        category = claims.topic(doc.title)
        for i, segment in enumerate(doc.segments, 1):
            ref = f"{sid}.v{version}.c{i}"
            cursor = self.db.execute(
                """INSERT INTO kb_chunks(ref,source_id,ordinal,locator,day,text,role,topic)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    ref,
                    sid,
                    i,
                    segment.locator,
                    segment.day,
                    segment.text,
                    segment.role,
                    claims.topic(segment.text, category),
                ),
            )
            self.db.execute(
                "INSERT INTO kb_fts(rowid,words,concepts) VALUES (?,?,?)",
                (cursor.lastrowid, *retrieval.index_tokens(segment.text)),
            )
            if doc.kind in {"note", "pdf"}:
                for assertion in claims.extract(segment.text, segment.role):
                    self.db.execute(
                        "INSERT INTO kb_assertions VALUES(?,?,?,?,?,?,?)",
                        (ref, *assertion),
                    )
                    current.add(assertion[0])
        return current

    def import_path(self, path: Path, *, day: str | None = None, sync: bool = False) -> list[dict]:
        """Import a snapshot. Explicit directory sync prunes only that directory's membership."""
        root, files = discover(Path(path))
        directory = root.is_dir()
        if sync and not directory:
            raise ValueError("sync 仅适用于明确授权的目录")
        owner = ("dir:" if directory else "file:") + os.path.normcase(str(root))
        snapshot = []
        total = 0
        day = _day(day)
        for file in files:
            doc = read_document(file, day)
            total += sum(len(s.text) for s in doc.segments)
            if total > 16_000_000:
                raise ValueError("本批解析文本过大，请分批导入")
            snapshot.append(doc)
        with _write(self.db):
            result = [self._put(doc, owner) for doc in snapshot]
            if sync:
                seen = {r["source_id"] for r in result}
                members = self.db.execute(
                    "SELECT source_id FROM kb_members WHERE owner=?", (owner,)
                ).fetchall()
                for member in members:
                    sid = member["source_id"]
                    if sid not in seen:
                        removed = self._prune(owner, sid)
                        if removed:
                            result.append(removed)
        return result

    def _prune(self, owner: str, sid: str) -> dict | None:
        self.db.execute("DELETE FROM kb_members WHERE owner=? AND source_id=?", (owner, sid))
        if self.db.execute("SELECT 1 FROM kb_members WHERE source_id=?", (sid,)).fetchone():
            return None
        row = self.db.execute(
            f"SELECT {_METADATA} FROM kb_sources WHERE source_id=?", (sid,)
        ).fetchone()
        self.db.execute("DELETE FROM kb_sources WHERE source_id=?", (sid,))
        return dict(row, status="removed")

    def import_git(self, repo: Path, *, limit: int = 100) -> dict:
        doc = git_document(repo, limit)
        with _write(self.db):
            return self._put(doc, doc.source)

    def import_chat(self, name: str, messages: list[dict], *, day: str | None = None) -> dict:
        doc = chat_document(name, messages, _day(day))
        with _write(self.db):
            return self._put(doc, doc.source)

    def remove(self, source_id: str) -> bool:
        with _write(self.db):
            return (
                self.db.execute("DELETE FROM kb_sources WHERE source_id=?", (source_id,)).rowcount
                > 0
            )

    def sources(self) -> list[dict]:
        return [
            dict(row)
            for row in self.db.execute(f"SELECT {_METADATA} FROM kb_sources ORDER BY source")
        ]

    def resolve_source(self, source: str | None) -> str | None:
        return retrieval.resolve_source(self.db, source)

    def history(self, source_id: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM kb_history WHERE source_id=? ORDER BY version", (source_id,)
        )
        return [
            dict(row, added=json.loads(row["added"]), withdrawn=json.loads(row["withdrawn"]))
            for row in rows
        ]

    def search(
        self,
        query: str,
        *,
        limit: int = 6,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        mode: str = "hybrid",
        project: str | None = None,
    ) -> list[dict]:
        since, until = _day(since), _day(until)
        if since and until and since > until:
            raise ValueError("起始日期不可晚于结束日期")
        return retrieval.search(
            self.db,
            query,
            limit=limit,
            source=source,
            since=since,
            until=until,
            mode=mode,
            project=project,
        )

    def get(self, ref: str) -> dict | None:
        return retrieval.lookup(self.db, ref)

    def on_day(self, day: str) -> list[dict]:
        return retrieval.browse(self.db, since=_day(day), until=_day(day))

    def claims(self, **filters) -> list[dict]:
        filters["source"] = self.resolve_source(filters.get("source"))
        return claims.snapshot(self.db, **filters)

    def graph(self) -> dict:
        return claims.graph(self.claims())

    def wiki(self, topic: str = "") -> str:
        return claims.wiki(self.db, topic)

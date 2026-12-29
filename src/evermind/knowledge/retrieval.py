"""FTS5/BM25 与本地稀疏词频向量。两路以互惠排名融合，不使用外部模型。"""

import math
import os
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+|[^\W_\u3400-\u9fffA-Za-z0-9]+")
_STOP = {
    "什么",
    "怎么",
    "怎样",
    "如何",
    "为什么",
    "为何",
    "是否",
    "这个",
    "一下",
    "请问",
    "the",
    "what",
    "how",
    "and",
    "why",
    "is",
    "of",
    "to",
    "do",
    "a",
    "in",
}
# Explanatory bilingual expansion. These are explicit equivalences, not learned embeddings.
_ALIASES = (
    ("agent", "智能体"),
    ("rag", "检索增强生成"),
    ("memory", "记忆"),
    ("context", "上下文"),
    ("llm", "大模型"),
    ("tool", "工具"),
    ("retry", "retries", "重试"),
    ("timeout", "超时"),
    ("prompt", "提示词"),
    ("retrieval", "搜索", "检索"),
    ("embedding", "嵌入", "向量"),
    ("cache", "缓存"),
    ("interview", "面试"),
    ("workflow", "工作流"),
    ("async", "异步"),
    ("concurrency", "并发"),
    ("permission", "权限"),
    ("default", "默认"),
    ("cancel", "取消"),
)
_FIELDS = """c.ref,s.source,s.source_id,s.kind,s.title,s.version,c.locator,
             c.day,c.text,c.role,c.topic,c.ordinal"""
_JOIN = "kb_chunks c JOIN kb_sources s USING(source_id)"


def _features(text: str, *, query: bool = False) -> tuple[list[str], list[str]]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    if query:
        for filler in ("请问", "为什么", "是否", "是什么", "怎么", "如何", "请查证", "为何"):
            normalized = normalized.replace(filler, " ")
    terms = []
    for word in _TOKEN.findall(normalized):
        if "\u3400" <= word[0] <= "\u9fff":
            terms.extend(word[i : i + 2] for i in range(len(word) - 1))
            # A single Chinese term can still be looked up without a segmenter.
            if not query or len(word) == 1:
                terms.extend(word)
        else:
            terms.append(word[:80])
    terms = [w for w in terms if w not in _STOP]
    term_set = set(terms)
    expanded = terms.copy()
    for index, aliases in enumerate(_ALIASES):
        if any(t in term_set or (not t.isascii() and t in normalized) for t in aliases):
            expanded.extend([f"aliasconcept{index}"] * 3)
    return terms, expanded


def index_tokens(text: str) -> tuple[str, str]:
    words, concepts = _features(text)
    return " ".join(words), " ".join(concepts)


def _norm(vector: Counter) -> float:
    return math.sqrt(sum(value * value for value in vector.values()))


def _rank(
    db: sqlite3.Connection, terms: list[str], filters: str, args: list, limit: int, *, vector: bool
) -> list[tuple[str, float]]:
    if not terms:
        return []
    column = "concepts" if vector else "words"
    phrase = " OR ".join(f'"{word}"' for word in dict.fromkeys(terms))
    expression = column + " : (" + phrase + ")"
    sql = f"""SELECT c.ref, kb_fts.concepts, rank FROM kb_fts
              JOIN kb_chunks c ON c.rowid=kb_fts.rowid
              JOIN kb_sources s USING(source_id)
              WHERE kb_fts MATCH ? {filters}"""
    params = [expression, *args]
    if not vector:
        rows = db.execute(sql + " ORDER BY rank, s.source, c.ordinal LIMIT ?", [*params, limit])
        return [(row["ref"], -row["rank"]) for row in rows]
    question = Counter(terms)
    norm = _norm(question)
    scored = []
    # Citation IDs change on re-grant. Break ties by stable path and chunk order.
    for row in db.execute(sql + " ORDER BY s.source, c.ordinal", params):
        features = Counter(row["concepts"].split())
        dot = sum(n * features[t] for t, n in question.items())
        if dot:
            scored.append((row["ref"], dot / (norm * _norm(features))))
    scored.sort(key=lambda pair: -pair[1])
    return scored[:limit]


def resolve_source(db: sqlite3.Connection, source: str | None) -> str | None:
    """None is unrestricted. A missing or revoked selector must never widen the scope."""
    if source is None or source == "":
        return source
    if re.fullmatch(r"s[0-9a-f]{16}", source):
        row = db.execute("SELECT source_id FROM kb_sources WHERE source_id=?", (source,)).fetchone()
        return source if row else ""
    canonical = source if source.startswith("session:") else os.path.normcase(source)
    rows = db.execute(
        "SELECT source_id,source FROM kb_sources WHERE source=? OR title=? LIMIT 2",
        (canonical, source),
    ).fetchall()
    if len(rows) > 1:
        raise ValueError("来源不唯一，请使用来源编号")
    if not rows:
        return ""
    if os.path.isabs(source) or source.startswith(("session:", "git:")):
        if rows[0]["source"] != canonical:
            return ""
    return rows[0]["source_id"]


def _filters(
    source: str | None, since: str | None, until: str | None, project=None
) -> tuple[str, list]:
    filter_sql = ""
    args = []
    if source is not None:
        filter_sql += " AND s.source_id=?"
        args.append(source)
    if since:
        filter_sql += " AND c.day>=?"
        args.append(since)
    if until:
        filter_sql += " AND c.day<=?"
        args.append(until)
    if project is not None:
        if not isinstance(project, str) or not re.fullmatch(
            r"[A-Za-z0-9_\-\u4e00-\u9fff]{1,24}", project
        ):
            raise ValueError("项目筛选需为单个项目名称")
        # Pre-filter the ranked pool. The host must still resolve the exact named entity
        # after retrieval, since substring matches may include other projects.
        filter_sql += " AND instr(lower(c.text),?)>0"
        args.append(project.casefold())
    return filter_sql, args


def lookup(db: sqlite3.Connection, ref: str) -> dict | None:
    row = db.execute(f"SELECT {_FIELDS} FROM {_JOIN} WHERE c.ref=?", (ref,)).fetchone()
    return dict(row) if row else None


def browse(
    db: sqlite3.Connection,
    *,
    source: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = -1,
    project: str | None = None,
) -> list[dict]:
    where, args = _filters(source, since, until, project)
    sql = f"""SELECT {_FIELDS} FROM {_JOIN} WHERE 1 {where}
              ORDER BY c.day DESC, s.source, c.ordinal LIMIT ?"""
    return [dict(row) for row in db.execute(sql, [*args, limit])]


def search(
    db: sqlite3.Connection,
    query: str,
    *,
    limit: int,
    source: str | None,
    since: str | None,
    until: str | None,
    mode: str,
    project: str | None = None,
) -> list[dict]:
    if mode not in {"hybrid", "bm25", "vector"} or not 1 <= limit <= 500:
        raise ValueError("mode 应为 hybrid、bm25 或 vector，limit 应在 1 到 500 之间")
    source = resolve_source(db, source)
    if not query.strip():
        return [
            dict(item, score=0.0)
            for item in browse(
                db, source=source, since=since, until=until, limit=limit, project=project
            )
        ]
    words, features = _features(query[:2048], query=True)
    where, args = _filters(source, since, until, project)
    scores = defaultdict(float)
    for method, terms in (("vector", features), ("bm25", words)):
        if mode not in {method, "hybrid"}:
            continue
        depth = max(30, limit * 4) if mode == "hybrid" else limit
        ranked = _rank(db, terms[:128], where, args, depth, vector=(method == "vector"))
        for position, (ref, score) in enumerate(ranked, 1):
            scores[ref] += 1 / (60 + position) if mode == "hybrid" else score
    results = []
    for ref in sorted(scores, key=lambda r: -scores[r])[:limit]:
        if row := lookup(db, ref):
            results.append(dict(row, score=round(scores[ref], 10)))
    return results

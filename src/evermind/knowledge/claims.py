"""Evidence-backed claims and local, regenerable Markdown views."""

import hashlib
import html
import json
import re
import sqlite3
import unicodedata
from collections import defaultdict
from decimal import Decimal

_TOPICS = {
    "工具与权限": ("timeout", "tool", "permission", "工具", "权限", "取消", "超时"),
    "模型调用": ("model", "sdk", "llm", "模型", "retry", "retries", "重试", "token"),
    "知识检索": ("rag", "search", "检索", "向量", "知识库", "索引", "embedding", "wiki"),
    "记忆与上下文": ("上下文", "context", "memory", "记忆"),
    "智能体编排": ("agent", "workflow", "智能体", "编排", "工作流"),
    "面试与岗位": ("面试", "interview", "岗位"),
}
_MULTI = {"支持", "提供", "包含", "关联", "相关", "依赖", "supports", "includes", "uses"}
_NATURAL = re.compile(
    r"(?P<subject>[\w.+-]{1,48}?)\s*(?:的)?\s*"
    r"(?P<predicate>(?:默认)?(?:超时时间|超时|重试次数|重试策略|重试|端口|版本|模型))"
    r"\s*(?:默认为|默认是|为|是|=|:|：)?\s*"
    r"(?P<value>\d+(?:\.\d+)?\s*(?:秒|毫秒|分钟|次|ms|s)?|不重试|启用|关闭|禁用)"
)
_CONFIG = re.compile(
    r"(?:(?P<subject>[\w.-]{1,64})\.)?(?P<prop>[a-zA-Z_]\w{0,64})"
    r"\s*=\s*(?P<value>[\w./+-]{1,72})"
)
_ASSERT = re.compile(r"^(?:claim|主张|断言)\s*[:：]\s*(.+)$", re.I)


def topic(text: str, default: str = "其他") -> str:
    text = text.casefold()
    for name, keywords in _TOPICS.items():
        if any(word in text for word in keywords):
            return name
    return default


def _normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _value(text: str) -> str:
    normalized = _normal(text)
    if normalized == "半分钟":
        return "30秒"
    number = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(秒|s|毫秒|ms|分钟|min|次)?", normalized)
    if not number:
        return normalized
    unit = number[2]
    factor = {"毫秒": Decimal("0.001"), "ms": Decimal("0.001"), "分钟": 60, "min": 60}
    value = Decimal(number[1]) * factor.get(unit, 1)
    return format(value.normalize(), "f") + ("" if unit in (None, "次") else "秒")


def _key(*parts: str) -> str:
    data = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()[:24]


def extract(text: str, role: str) -> list[tuple]:
    """仅接受明确定义的断言，避免把问句、建议、模型草稿自动升级为事实。"""
    if role != "author":
        return []
    rows = {}
    for raw in text.splitlines():
        line = raw.strip(" -*`\t。.;；")
        subject = predicate = value = scope = ""
        if record := _ASSERT.fullmatch(line):
            fields = [field.strip() for field in record[1].split("|")]
            if len(fields) not in (3, 4):
                continue
            subject, predicate, value = fields[:3]
            if len(fields) == 4:
                scope = fields[3]
        elif any(
            word in line for word in ("建议", "可能", "预计", "计划", "应该", "假设", "？", "?")
        ):
            continue
        elif match := _NATURAL.fullmatch(line):
            subject, predicate, value = match.group("subject", "predicate", "value")
            predicate = predicate.replace("超时时间", "超时")
        elif match := _CONFIG.fullmatch(line):
            subject = match["subject"] or match["prop"]
            predicate = match["prop"] if match["subject"] else "配置值"
            value = match["value"]
        if not subject or not predicate or not value or len(line) > 380:
            continue
        slot = _key(_normal(subject), _normal(predicate), _normal(scope))
        claim_id = "claim-" + _key(slot, _value(value))
        rows[claim_id] = (claim_id, slot, subject, predicate, value, scope)
    return list(rows.values())


def snapshot(db: sqlite3.Connection, *, source=None, since=None, until=None) -> list[dict]:
    claims: dict[str, dict] = {}
    slots = defaultdict(set)
    # Group only evidence inside this request's scope, before identifying conflicts.
    sql = "SELECT a.*,c.topic FROM kb_assertions a JOIN kb_chunks c USING(ref) WHERE 1"
    params = []
    for condition, value in (("c.source_id=?", source), ("c.day>=?", since), ("c.day<=?", until)):
        if value is not None:
            sql += " AND " + condition
            params.append(value)
    sql += " ORDER BY a.subject,a.predicate,a.scope,a.value,a.ref"
    for row in db.execute(sql, params):
        cid = row["id"]
        slots[row["slot"]].add(cid)
        current = claims.setdefault(
            cid,
            dict(
                id=cid,
                subject=row["subject"],
                predicate=row["predicate"],
                value=row["value"],
                scope=row["scope"],
                topic=row["topic"],
                refs=[],
                slot=row["slot"],
            ),
        )
        current["refs"].append(row["ref"])
    for item in claims.values():
        peers = slots[item.pop("slot")]
        conflict = _normal(item["predicate"]) not in _MULTI and len(peers) > 1
        item["status"] = "conflict" if conflict else "active"
        item["conflicts"] = sorted(peers - {item["id"]}) if conflict else []
    return list(claims.values())


def graph(claims: list[dict]) -> dict:
    """Typed nodes distinguish subjects, values, assertions, and current evidence."""
    nodes = {}
    edges = []
    for item in claims:
        cid = item["id"]
        left = "entity-" + _key(_normal(item["subject"]))
        right = "value-" + _key(_value(item["value"]))
        nodes[left] = dict(id=left, type="entity", label=item["subject"])
        nodes[right] = dict(id=right, type="value", label=item["value"])
        nodes[cid] = dict(
            id=cid,
            type="claim",
            label=item["predicate"],
            scope=item["scope"],
            status=item["status"],
        )
        edges.extend(
            [
                dict(source=left, target=cid, relation="主张"),
                dict(source=cid, target=right, relation="取值"),
            ]
        )
        for ref in item["refs"]:
            nodes[ref] = dict(id=ref, type="evidence", label=ref)
            edges.append(dict(source=ref, target=cid, relation="支持"))
        for peer in item["conflicts"]:
            if cid < peer:
                edges.append(dict(source=cid, target=peer, relation="冲突"))
    return dict(nodes=list(nodes.values()), edges=edges)


def _plain(text: str) -> str:
    # Keep Markdown from the source inert, including images and links.
    safe = html.escape(" ".join(text.split()))
    return re.sub(r"([\\`*_{}\[\]()#+.!|~>-])", r"\\\1", safe)


def wiki(db: sqlite3.Connection, query: str) -> str:
    """Render from current evidence only. No repeated model summaries or cached excerpts."""
    lines = ["# EverMind · 知识专题", "", "摘录须回查原文。聊天保留说话人，冲突值并列待核实。"]
    match = query.strip().casefold()
    selected = set()
    heading = ""
    sql = """SELECT c.*,s.title FROM kb_chunks c JOIN kb_sources s USING(source_id)
             ORDER BY c.topic,c.day DESC,s.source,c.ordinal"""
    for row in db.execute(sql):
        if not any(match in row[field].casefold() for field in ("topic", "title", "text")):
            continue
        if heading != row["topic"]:
            heading = row["topic"]
            lines.extend(["", "## " + heading, ""])
        selected.add(row["ref"])
        fragment = row["text"][:220]
        if len(fragment) < len(row["text"]):
            fragment += "…"
        lines.append(
            f"- {_plain(fragment)}　— {_plain(row['title'])} · {row['locator']} · "
            f"{row['day']} · {row['role']} · `{row['ref']}`"
        )
    if not selected:
        lines.extend(["", "当前没有匹配的来源。"])
        return "\n".join(lines)
    claims = snapshot(db)
    visible = {
        cid
        for item in claims
        if selected.intersection(item["refs"])
        for cid in [item["id"], *item["conflicts"]]
    }
    if visible:
        lines.extend(["", "## 可核查主张", ""])
        for item in claims:
            if item["id"] not in visible:
                continue
            flag = "⚠️ 冲突" if item["status"] == "conflict" else "待核实"
            detail = " · ".join(
                _plain(item[k]) for k in ("subject", "predicate", "value", "scope") if item[k]
            )
            refs = " ".join(f"`{ref}`" for ref in item["refs"])
            lines.append(f"- {flag} · {detail}　{refs}")
    return "\n".join(lines)

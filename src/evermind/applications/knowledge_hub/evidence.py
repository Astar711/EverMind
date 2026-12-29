"""Extractive answers from resolvable, versioned references."""

import re
from collections import defaultdict

from evermind.knowledge.retrieval import index_tokens

WIDTH = {"brief": 96, "normal": 210, "full": 420}


def terms(text):
    text = re.sub(
        r"请问|为什么|怎么|是什么|是否|如何|有哪些|帮我|告诉我|请查证|请解释|一下|关于", " ", text
    )
    return {x for x in index_tokens(text)[1].split() if len(x) > 1 or x.isdigit()}


def overlap(query, text):
    wanted = terms(query)
    if not wanted:
        return int(bool(query.strip()) and query.casefold() in text.casefold())
    shared = wanted & terms(text)
    # A lone accidental Chinese bigram from a long question is a weak match.
    if len(wanted) > 3 and len(shared) == 1:
        term = next(iter(shared))
        if not term.isascii() or term in ("evermind", "agent", "project"):
            return 0
    return len(shared)


def supports_field(query, quote):
    """A topical result is too weak for a request for a concrete field or measurement."""
    q = query.casefold()
    # A request for a definition does not require a measured value.
    if re.search(
        r"什么是|什么意思|如何理解|怎么理解|如何计算|怎么计算|定义|概念|"
        r"(?:召回率|准确率|正确率|延迟|版本号|耗时)是什么|"
        r"\b(?:define|explain|what is (?:an? )?(?:accuracy|latency))\b",
        q,
    ) and not re.search(r"多少|实测|具体数值", q):
        return True
    if not re.search(
        r"多少|几[次秒天个元]|哪[一款种个版]|是什么|给出|实测|具体|查一下"
        r"|\b(what|which|how many)\b",
        q,
    ):
        return True
    s = quote.casefold()
    checks = (
        (r"邮箱|电子邮件|\be-?mail\b", r"[\w.+-]+@[\w.-]+\.\w+"),
        (r"版本号|哪个版本|哪一版|\bversion\b", r"(?:版本|version|v)\s*[:=为是]?\s*\d|\d+\.\d+"),
        (r"价格|费用|金额|多少钱|成本多少|账单|\bprice\b", r"[$¥￥€]\s*\d|\d\s*(?:元|美元|usd|块)"),
        (r"毫秒|耗时|延迟|\blatency\b", r"\d\s*(?:毫秒|秒|分钟|ms\b|s\b|seconds?\b)"),
        (r"百分之|准确率|召回率|正确率|\baccuracy\b", r"\d\s*[%％]|百分之|0\.\d"),
    )
    if any(re.search(field, q) and not re.search(value, s) for field, value in checks):
        return False
    percentile = r"(?<![a-z0-9])p\d{2,3}(?!\d)"
    return set(re.findall(percentile, q)) <= set(re.findall(percentile, s))


def compact(query, previous):
    """Only inherit a prior question on an explicit follow-up; never inject old answers."""
    if previous and re.match(r"^(刚才|接着|那|继续|它|这个|上面|还有呢|再说)", query):
        return previous[-220:] + " " + query[:750]
    return query


def fuse(batches):
    scores = defaultdict(float)
    for batch in batches:
        for position, ref in enumerate(batch, 1):
            scores[ref] += 1 / (60 + position)
    return sorted(scores, key=lambda ref: -scores[ref])


def excerpt(query, text, width):
    lines = [s.strip() for s in re.split(r"(?<=[。！？])|[\r\n]+", text) if s.strip()]
    if not lines:
        return ""

    def relevance(line):
        score = overlap(query, line)
        return score > 0 and supports_field(query, line), score

    best = max(lines, key=relevance)
    if len(best) <= width:
        return best
    # Stable across process hash seeds when several matched words share a length.
    words = sorted(terms(query), key=lambda w: (-len(w), w))
    start = next((best.casefold().find(t) for t in words if t in best.casefold()), 0)
    i = max(0, min(start - width // 3, len(best) - width))
    return ("…" if i else "") + best[i : i + width] + ("…" if i + width < len(best) else "")


def render(state, get, claims):
    query = state["verification_query"]
    refs = state["refs"]
    valid = [item for ref in refs if (item := get(ref))]
    detail = state["detail"]
    width = WIDTH[detail]
    citations = []
    quotes = set()
    # Prevent a source update from making an existing reference look current.
    for item in valid:
        quote = excerpt(query, item["text"], width)
        if not quote or (quote, item["source_id"]) in quotes:
            continue
        quotes.add((quote, item["source_id"]))
        citations.append(
            {k: item[k] for k in ("ref", "source", "day", "kind", "locator", "role")}
            | {"quote": quote}
        )
    conflicts = []
    active = {r["ref"] for r in valid}
    for c in claims:
        if c["status"] == "conflict" and active.intersection(c["refs"]):
            conflicts.append(f"{c['subject']} / {c['predicate']}")
    if not citations:
        msg = "原引用已更新或撤销，请重新检索。" if refs else "没有找到可核对的依据，暂时无法回答。"
        return dict(answer=msg, citations=[], quality="unknown", conflicts=[])
    lines = ["依据当前可查的原文，摘录如下。"]
    if conflicts:
        lines = ["⚠️ 资料存在冲突，不能直接认定哪一条正确。" + "、".join(dict.fromkeys(conflicts))]
    if len(valid) < len(refs):
        lines.append("部分依据已失效，仅展示仍可核对的片段。")
    for item in citations:
        lines.append(f"[{item['ref']}] {item['quote']}")
        lines.append(f"  · {item['source']} / {item['locator']} / {item['day']} / {item['role']}")
    if re.search("重试|retr(y|ies)", query, re.I) and not any(
        re.search(r"max_retries.{0,7}\d+|不重试|重试.{0,6}\d+|关闭.{0,4}重试", c["quote"], re.I)
        for c in citations
    ):
        lines.append("未找到明确的重试配置，是否重试仍未知。")
    return dict(
        answer="\n".join(lines),
        citations=citations,
        conflicts=list(dict.fromkeys(conflicts)),
        quality="conflict" if conflicts else "extractive",
    )

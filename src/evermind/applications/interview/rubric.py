"""本地可解释要点匹配。分数只表示原文要点覆盖，不能评判语义真伪。"""

import re
from unicodedata import normalize

# 同义项用于匹配，评分点只能取自本次引用的原文。
_GROUPS = (
    ("检索", "retrieval"),
    ("召回", "recall"),
    ("向量", "embedding"),
    ("分块", "切分", "chunking"),
    ("重排", "rerank", "reranking"),
    ("引用", "出处", "citation"),
    ("索引", "index"),
    ("依据", "证据"),
    ("超时", "timeout"),
    ("权限", "授权"),
    ("参数", "arguments"),
    ("取消", "cancel"),
    ("幂等", "idempotency"),
    ("去重",),
    ("白名单",),
    ("事务", "transaction"),
    ("检查点", "checkpoint"),
    ("回滚", "rollback"),
    ("流式", "streaming"),
    ("上下文", "context"),
    ("缓存", "cache"),
    ("并发", "concurrency"),
    ("异步", "async"),
    ("调用",),
    ("用量",),
    ("适配器", "adapter"),
    ("恢复", "recovery"),
    ("反思",),
    ("持久化",),
    ("工具", "tool"),
    ("记忆", "memory"),
    ("规划", "planning"),
    ("校验", "验证"),
    ("面试",),
    ("知识图谱",),
    ("冲突",),
    ("增量",),
    ("分词",),
    ("切片",),
)
_TECH = re.compile(r"[a-zA-Z][a-zA-Z_0-9.-]{1,34}")
_STOP = {"to", "the", "is", "an", "at", "in", "or", "and", "with", "it", "of", "for", "on"}
_RETRIES = re.compile(
    r"(?:(?<![a-z0-9_])max_retries\s*=\s*|重试次数\s*[为是=]?\s*)([0-9]+)(?![0-9]|\.[0-9])"
    r"|重试\s*([0-9]+)\s*次|([0-9]+)\s*次重试|不重试|零次重试"
)


def _normal(value: str) -> str:
    return " ".join(normalize("NFKC", value).lower().split())


def _contains(sentence: str, term: str) -> bool:
    if term.startswith("max_retries="):
        return term in _retries(sentence)
    if term.isascii():
        return re.search(rf"(?<![a-z0-9_]){re.escape(term)}(?![a-z0-9_])", sentence) is not None
    return term in sentence


def _retries(value: str) -> list[str]:
    return [
        "max_retries=" + next((part for part in match.groups() if part), "0")
        for match in _RETRIES.finditer(value)
    ]


def points(evidence: str, topic: str, project: str) -> list[tuple[str, ...]]:
    """提取原文中至多五项。优先数字配置，其后按原文顺序。"""
    original = _normal(evidence)
    base = _normal(f"{topic} {project}")
    # 配置名和值算同一个要点，不能因写对字段名而把错误的重试次数判成满分。
    result = [(term,) for term in dict.fromkeys(_retries(original))][:5]
    if len(result) == 5:
        return result
    options = []
    for group in _GROUPS:
        matched = [t for t in group if _contains(original, t)]
        if not matched or any(_contains(base, t) for t in group):
            continue
        name = matched[0]
        options.append((original.index(name), (name, *(t for t in group if t != name))))
    known = {t for group in _GROUPS for t in group}
    for match in _TECH.finditer(original):
        term = match[0].rstrip(".-")
        if term.endswith(".max_retries"):
            continue
        if term not in _STOP | known | {"max_retries"} and term and not _contains(base, term):
            options.append((match.start(), (term,)))
    for _, item in sorted(options):
        if item not in result:
            result.append(item)
        if len(result) >= 5:
            return result
    if not result:
        # 无预设术语时只用可查证的短语，不生成不存在的知识点。
        for part in re.split(r"[。！？,.，：:、\n；;]", original):
            term = part.replace(_normal(topic), "").replace(_normal(project), "").strip(" #*\x60")
            if 2 <= len(term) <= 24 and (term,) not in result:
                result.append((term,))
    return result[:5]


def grade(evidence: str, topic: str, project: str, answer: str) -> dict:
    required = points(evidence, topic, project)
    if not required:
        raise ValueError("原文缺少可核验的评分要点")
    normalized = re.sub(r"\s*=\s*", "=", _normal(answer))
    matched, missing = [], []
    for group in required:
        present = any(_contains(normalized, item) for item in group)
        (matched if present else missing).append(group[0])
    score = round(100 * len(matched) / len(required))
    if missing:
        follow_up = f"请补充说明「{missing[0]}」在这个方案里起什么作用，怎样在项目中验证？"
        suggestion = "请回查引用，再用自己的话解释遗漏部分。"
    else:
        follow_up = f"若「{matched[0]}」相关的前提失效，如何定位问题并设计反例？"
        suggestion = "尝试给出反例，核对结论适用的边界。"
    return {
        "score": score,
        "matched": matched,
        "missing": missing,
        "feedback": f"原文要点覆盖 {len(matched)}/{len(required)}。{suggestion}"
        "本地词项匹配不判定语义正误或是否掌握。",
        "follow_up": follow_up,
    }

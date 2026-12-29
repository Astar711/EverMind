"""Two-channel research over authorized, already ingested information."""

import re


def missing_channels(refs):
    return [
        name
        for name, public in (("local", False), ("public", True))
        if not any(ref.startswith("news-") == public for ref in refs)
    ]


def follow_up(query: str) -> str:
    """Extract topic names from the user's question only. Never build a network URL."""
    subjects = re.findall(r"[A-Za-z][A-Za-z0-9_+-]*", query)
    if subjects:
        return " ".join(dict.fromkeys(subjects[:8]))
    return (
        re.sub(
            r"我想知道|请帮我|能否|情况|最近|目前|结合|对照|我的笔记|公开信息|有哪些", " ", query
        ).strip()
        or query
    )


def describe(question, answer, citations, conflicts):
    limitations = ["公开侧只覆盖已订阅和入库的快照，发布时间与收录时间可能不同。"]
    questions = []
    refs = [item["ref"] for item in citations]
    missing = missing_channels(refs)
    if "public" in missing:
        limitations.append("没有可核对的公开条目。")
        questions.append("能否从原始公告、论文或项目发布记录独立查证？")
    if "local" in missing:
        limitations.append("个人资料未能印证这个主题。")
        questions.append("个人项目中是否有实现记录或可复现的验证？")
    if conflicts:
        questions.append("冲突的主张是否来自不同版本或生效范围？")
    if not questions:
        questions.append("公开资料的适用版本和本地实践条件是否一致？")
    groups = {"个人资料": [], "公开订阅": []}
    for item in citations:
        key = "公开订阅" if item["kind"] == "public" else "个人资料"
        groups[key].append(item["ref"])
    parts = [f"# 研究记录 · {question}", answer, "## 来源覆盖"]
    for label, values in groups.items():
        parts.append(label + "　" + ("、".join(values) if values else "缺少依据"))
    parts.extend(["## 局限", *limitations, "## 待验证", *questions])
    return {
        "answer": "\n\n".join(parts),
        "limitations": limitations,
        "questions": questions,
        "channels": groups,
    }

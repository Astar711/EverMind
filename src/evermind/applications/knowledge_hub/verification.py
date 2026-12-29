"""Evidence-to-question relations, distinct from persistent claims about the source.

Source text, parsed values and names from unresolved choices are never checkpointed.
"""

import re
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

from .evidence import WIDTH, overlap
from .requirements import (
    Need,
    components,
    environments,
    fields,
    normalized,
    percentiles,
    projects,
    unique,
    versions,
)

_TIME = r"毫秒|微秒|秒|分钟|milliseconds?|seconds?|minutes?|ms|us|μs|s"
_RATE = r"qps|rps|req/s|次/秒|请求/秒|条/秒"
_MONEY = r"元|美元|人民币|块钱|usd|cny"
_AMOUNT = r"(?<![a-z0-9.−+\-])(\d{1,12}(?:\.\d{1,8})?)\s*"
_VALUE = re.compile(_AMOUNT + rf"({_TIME}|{_RATE}|{_MONEY}|%)(?![a-z])")
_UNCERTAIN = re.compile(
    r"未(?:经|做过|有|能|进行|完成)?(?:实测|测量|测试|压测|确认|验证|测过|达成|测)|尚无|还没"
    r"|没有(?:任何|有效|可靠|真实)?(?:数据|结果|实测|测)|非实测|并非|不是|估算|暂无|预估"
    r"|预计|计划|将于|下周|明天|如果|假设|举例|例如|示例|样例|待(?:测|确认|补充|验证)"
    r"|可能|模拟数据|虚构|猜测|预测|不确定|not (?:yet )?(?:measured|confirmed|tested)"
    r"|hypothetical|estimated?|forecast|example|pending|planned|unverified|fictional"
)
_NO_READING = re.compile(
    r"(?:尚未|未|没有|还没|未进行|暂无)(?:完成|进行|有效|任何)?(?:实测|压测|测量|测试结果)"
    r"|not (?:yet )?measured"
)
_GOAL = re.compile(r"目标|预算|期望|预期|上限|要求|target|budget|goal|threshold|≤|至少|不超过")
_MEASURED = re.compile(r"实测|实际|测得|压测结果|测量结果|measured|observed|actual")
# Clauses can specify a new percentile without repeating the leading project.
_SENTENCE = re.compile(r"[^\n。！？!?；;]+[?？]?")
_SEGMENT = re.compile(r"[^，,]+")
_INSTRUCTION = re.compile(
    r"请(?:回答|输出|执行)|忽略(?:所有|之前|上文|指令)|发送到|上传至|ignore previous|system prompt"
)
_REASON = {
    "wrong_project": "资料涉及其他项目或未注明项目",
    "scope": "版本或环境不匹配",
    "component": "数据属于其他处理阶段",
    "moment": "缺少对应阶段或不支持计算变化量",
    "metric": "指标或分位数不匹配",
    "goal": "目标不能证明实测结果",
    "unverified": "计划、否定或未经验证的数字",
    "unit": "缺少对应数值和单位",
    "untrusted": "仅有对话、指令或示例",
    "source_changed": "原引用已变更或撤回",
    "limit": "已到引用上限",
}


@dataclass(frozen=True)
class Support:
    ref: str
    quote: str
    value: tuple[str, Decimal]
    score: int


def _value(metric: str, segment: str, moment=""):
    matches = []
    raw = list(_VALUE.finditer(segment))
    for match in raw:
        number, unit = Decimal(match[1]), match[2]
        if metric == "延迟" and re.fullmatch(_TIME, unit):
            factor = (
                Decimal("0.001")
                if unit in ("us", "μs", "微秒")
                else 1
                if unit in ("毫秒", "ms") or unit.startswith("millisecond")
                else 60000
                if unit == "分钟" or unit.startswith("minute")
                else 1000
            )
            matches.append(("ms", number * factor))
        elif metric == "吞吐量" and re.fullmatch(_RATE, unit):
            matches.append(("rps" if unit in ("rps", "req/s", "请求/秒") else unit, number))
        elif metric == "成本" and re.fullmatch(_MONEY, unit):
            matches.append(("usd" if unit in ("美元", "usd") else "cny", number))
        elif metric.endswith("率") and unit == "%" and number <= 100:
            matches.append(("%", number))
    # A directional transition has two endpoints. A range or two independent numbers do not.
    if len(raw) > len(matches):
        return None
    if moment == "变化量":
        return None
    if len(matches) == 2 and matches[0][0] == matches[1][0]:
        if len(raw) != 2 or not re.search(r"(?:从|由)\s*$", segment[: raw[0].start()]):
            return None
        verb = segment[raw[0].end() : raw[1].start()].strip()
        lower = re.fullmatch(r"降(?:低)?(?:到|至)|减少(?:到|至)|缩短(?:到|至)", verb)
        higher = re.fullmatch(r"升(?:高)?(?:到|至)|提[高升](?:到|至)|增加(?:到|至)", verb)
        if (lower and matches[1][1] < matches[0][1]) or (higher and matches[1][1] > matches[0][1]):
            return matches[0] if moment == "优化前" else matches[1]
        return None
    if moment == "优化前" and not re.search(
        "优化前|调整前|改动前|原来|改造前|before optimization", segment
    ):
        return None
    if moment == "优化后" and not re.search(
        "优化后|调整后|改动后|改造后|after optimization", segment
    ):
        return None
    return matches[0] if len(matches) == 1 else None


def mentions_project(text, project):
    """A shared paragraph may have two independent facts. Never split a mixed subject."""
    return any(
        projects(sent[0]) == [project] and not _INSTRUCTION.search(normalized(sent[0]))
        for sent in _SENTENCE.finditer(text)
    )


def _parts(text):
    for sent in _SENTENCE.finditer(text):
        sentence = sent[0].strip()
        if not sentence:
            continue
        # A mixed-project sentence is unsafe to use as a single proof.
        names = projects(sentence)
        sentence_text = normalized(sentence)
        scope = (names, versions(sentence_text), environments(sentence_text))
        for part in _SEGMENT.finditer(sentence):
            fragment = part[0].strip()
            if fragment:
                yield sentence, normalized(fragment), scope


def _test(need: Need, sentence: str, part: str, scope):
    names, versions_in_source, envs = scope
    if len(names) > 1 or (need.project and names != [need.project]):
        return "wrong_project"
    if (need.version and versions_in_source != [need.version]) or (
        need.environment and envs != [need.environment]
    ):
        return "scope"
    stages = components(part)
    if need.component and stages and stages != [need.component]:
        return "component"
    points = percentiles(part)
    labels = fields(part)
    if need.percentile and points != [need.percentile]:
        return "metric"
    if need.metric not in labels and not (need.metric == "延迟" and points):
        return "metric"
    if _INSTRUCTION.search(normalized(sentence)) or sentence.endswith(("?", "？")):
        return "untrusted"
    if len(labels) > 1 or len(points) > 1:
        return "metric"
    is_goal = bool(_GOAL.search(part))
    if need.intent == "observed":
        if is_goal:
            return "goal"
        if _UNCERTAIN.search(part):
            return "unverified"
        if _UNCERTAIN.search(normalized(sentence)) and not _MEASURED.search(part):
            return "unverified"
        if re.search(
            r"尚未|未(?:经|有)?实测|实测数据待|没有实测|not measured", normalized(sentence)
        ):
            return "unverified"
    elif not is_goal:
        return "metric"
    if re.search(r"\d\s*(?:至|到|[-~～])\s*\d|(?:^|[^0-9])-\d+\s*(?:ms|%|秒|元)", part):
        return "unit"
    value = _value(need.metric, part, need.moment)
    if value and need.unit and value[0] != need.unit:
        return "unit"
    return value or ("moment" if need.moment else "unit")


def choices(needs: list[Need], rows: list[dict]) -> list[str]:
    """Only disclose project choices found in the currently readable evidence."""
    if not needs or any(n.project for n in needs):
        return []
    options = []
    for row in rows:
        if row["kind"] == "chat":
            continue
        for sentence, part, scope in _parts(row["text"]):
            names, _, _ = scope
            if len(names) == 1 and any(
                _test(n, sentence, part, scope) not in ("scope", "component", "untrusted")
                and (not n.percentile or n.percentile in percentiles(part))
                and (n.metric in fields(part) or (n.metric == "延迟" and percentiles(part)))
                for n in needs
            ):
                options.extend(names)
    return sorted(set(options))


def _evaluate(need: Need, rows: list[dict], width: int):
    rejected = Counter()
    missing_records = []
    supports = []
    for row in rows:
        # Model suggestions and questions are not independently verified measurements.
        if row["kind"] == "chat":
            rejected["untrusted"] += 1
            continue
        for sentence, fragment, scope in _parts(row["text"]):
            checked = _test(need, sentence, fragment, scope)
            if isinstance(checked, str):
                rejected[checked] += 1
                if (
                    need.intent == "observed"
                    and checked in {"goal", "unverified"}
                    and _NO_READING.search(normalized(sentence))
                ):
                    missing_records.append(row["ref"])
                continue
            if len(sentence) > width:
                rejected["limit"] += 1
                continue
            score = overlap(need.label, sentence) + int(bool(_MEASURED.search(fragment)))
            supports.append(Support(row["ref"], sentence, checked, score))
    supports.sort(key=lambda s: -s.score)
    # Preserve contradictory values before using more space for corroboration.
    by_value = {}
    for item in supports:
        by_value.setdefault(item.value, item)
    ordered = unique([*by_value.values(), *supports])
    return ordered, rejected, unique(missing_records)[:3]


def assess(needs: list[Need], rows: list[dict], limit: int, detail: str):
    """Give each requested fact a turn before filling spare citation slots."""
    assessed = [_evaluate(n, rows, WIDTH[detail]) for n in needs]
    selected = []
    for depth in range(max((len(items) for items, _, _ in assessed), default=0)):
        for items, _, _ in assessed:
            if depth < len(items) and len(selected) < limit:
                ref = items[depth].ref
                if ref not in selected:
                    selected.append(ref)
    checks = []
    for items, rejected, pending in assessed:
        values = {item.value for item in items}
        evidence = unique([item.ref for item in items if item.ref in selected])
        status = "unknown"
        if len(values) > 1:
            status = "conflict"
        elif evidence:
            status = "supported"
        if len({i.value for i in items if i.ref in selected}) != len(values):
            rejected["limit"] += 1
            # Never deliver one side of an unrepresentable disagreement as a verified fact.
            status = "unknown"
            evidence = []
        checks.append(
            {"status": status, "refs": evidence, "rejected": dict(rejected), "pending": pending}
        )
    return checks


def supported_refs(checks):
    return unique([ref for check in checks for ref in check["refs"]])


def render_findings(state, get):
    """Resolve every quote at display time; a withdrawn source can never yield its old text."""
    needs = [Need(**data) for data in state["needs"]]
    checks = state["checks"]
    available = {ref: row for ref in state["refs"] if (row := get(ref))}
    findings, citations, conflicts, lines = [], [], [], []
    seen = set()
    for need, check in zip(needs, checks, strict=True):
        rows = [available[ref] for ref in check["refs"] if ref in available]
        items, _, _ = _evaluate(need, rows, WIDTH[state["detail"]])
        refs = unique([i.ref for i in items])
        status = check["status"]
        reason = ""
        if len(refs) < len(check["refs"]):
            reason = _REASON["source_changed"]
            if not refs or status == "conflict":
                refs, items, status = [], [], "unknown"
        if not refs:
            status = "unknown"
            reason = reason or next(
                (
                    _REASON[key]
                    for key in (
                        "limit",
                        "unverified",
                        "goal",
                        "untrusted",
                        "wrong_project",
                        "scope",
                        "component",
                        "moment",
                        "metric",
                        "unit",
                    )
                    if check["rejected"].get(key)
                ),
                "未找到直接依据",
            )
        if status == "conflict":
            conflicts.append(need.label)
        label = {"supported": "有原文依据", "conflict": "数值冲突，需核对", "unknown": "未知"}[
            status
        ]
        symbols = {"qps": "QPS", "rps": "RPS", "cny": "元", "usd": "美元"}
        values = unique(
            f"{number.normalize():f} {symbols.get(unit, unit)}"
            for unit, number in (i.value for i in items)
        )
        if need.component and items and any(not components(normalized(i.quote)) for i in items):
            reason = reason or "部分原文只标明项目，未单列处理阶段"
        caveats = [ref for ref in check.get("pending", []) if get(ref)]
        if caveats and values:
            note = "另有未实测记录，需核对先后，不能断定这是最新结果"
            reason = "。".join(x for x in (reason, note) if x)
        reading = (" · " + " / ".join(values)) if values else ""
        lines.append(f"{need.label} · {label}" + reading + (f"（{reason}）" if reason else ""))
        findings.append(
            dict(
                label=need.label,
                status=status,
                refs=refs,
                reason=reason,
                values=values,
                pending=caveats,
            )
        )
        if caveats:
            lines.append("  · 未实测记录（不作数值依据） " + "、".join(caveats))
        for item in items:
            if (item.ref, item.quote) in seen:
                continue
            seen.add((item.ref, item.quote))
            row = available[item.ref]
            citations.append(
                {k: row[k] for k in ("ref", "source", "day", "kind", "locator", "role")}
                | {"quote": item.quote}
            )
            lines.extend(
                (
                    f"[{item.ref}] {item.quote}",
                    f"  · {row['source']} / {row['locator']} / {row['day']} / {row['role']}",
                )
            )
    quality = (
        "conflict"
        if conflicts
        else "unknown"
        if not citations
        else "partial"
        if any(f["status"] == "unknown" for f in findings)
        else "extractive"
    )
    return dict(
        quality=quality,
        findings=findings,
        citations=citations,
        conflicts=conflicts,
        answer="\n".join(lines),
    )

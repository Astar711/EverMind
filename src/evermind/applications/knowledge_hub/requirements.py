"""Bounded, offline fact decomposition. No source document can grant a new capability."""

import re
import unicodedata
from dataclasses import asdict, dataclass
from itertools import product

METRICS = {
    "延迟": r"延迟|耗时|响应时间|时延|latency|response time|用时",
    "吞吐量": r"吞吐(?:量|率)?|throughput|\b[qr]ps\b|每秒请求",
    "召回率": r"召回率|recall(?:@\d+)?",
    "准确率": r"准确率|正确率|accuracy",
    "精确率": r"精准率|精确率|precision",
    "成本": r"价格|费用|成本|金额|账单|花费|cost|price|开销",
    "成功率": r"成功率|success rate",
    "错误率": r"错误率|失败率|error rate|failure rate",
}
_PERCENTILE = re.compile(r"(?<![a-z0-9])p(?:50|75|8\d|9\d)(?:\.\d+)?(?!\d)")
_VERSION = re.compile(r"(?<![a-z0-9])v\d+(?:\.\d+){0,3}(?!\d)")
_ENV = {
    "生产": r"生产(?:环境)?|线上|production",
    "测试": r"测试环境|test environment",
    "预发": r"预发|staging",
    "本地": r"本地(?:环境)?|local environment",
}
_GOAL = re.compile(r"目标|预期|期望|预算|计划值|target|goal|budget")
_OBSERVED = re.compile(r"实测|测得|实际|压测结果|测试结果|measured|observed|actual")
_QUESTION = re.compile(
    r"多少|几(?:次|秒|毫秒|元)|是多少|什么水平|各为|各是|查[找询]|核实|核对|给出|对比|比较"
    r"|数据|目标值|数值|\b(?:how much|how many|what|compare|show)\b"
)
_DEFINITION = re.compile(
    r"是什么|什么意思|怎么测|如何测|怎么计算|如何计算|定义|解释|原理|概念|怎么优化|如何优化"
    r"|what does|how (?:do|to)|define|explain"
)
_PREFIXES = re.compile(
    r"^(?:(?:请|帮我|我想知道|想知道|请问|关于|一下|核实|查证|查一下|核对|查找|查询|查|给出|"
    r"在|问|继续|看|对于|我的|这个|那个|比较|对比|比|和|及|与|还是|或者|以及|另外|对|那|"
    r"之前的|分别|复盘|结合|评估|记录|其中|来自|这是|当前|目前|最新的)\s*)+"
)
_GENERIC = frozenset(
    (
        "",
        "某",
        "这个",
        "那个",
        "本",
        "该",
        "的",
        "两个",
        "各",
        "我们",
        "我",
        "我的",
        "不同",
        "所有",
        "各个",
        "其他",
        "什么",
        "哪个",
        "一个",
        "目标",
        "之前",
        "上一个",
        "另外一个",
    )
)


def normalized(text):
    return unicodedata.normalize("NFKC", text).casefold()


def unique(words):
    return list(dict.fromkeys(words))


def projects(text):
    """Read explicit markers only. Paths, arbitrary titles and user identity are not context."""
    text = normalized(text)
    names = []
    for match in re.finditer(r"([a-z0-9_\-\u4e00-\u9fff]{1,36}?)\s*项目", text):
        prefix = _PREFIXES.sub("", match[1]).strip("-")
        # "青松和白露项目" may use a shared suffix. Match two explicit markers separately.
        parts = re.split(r"以及|和|与", prefix) if len(prefix) >= 5 else [prefix]
        names.extend(
            p
            for p in parts
            if p not in _GENERIC
            and len(p) <= 24
            and not _PERCENTILE.fullmatch(p)
            and not _VERSION.fullmatch(p)
        )
    for match in re.finditer(
        r"(?:\bproject\s+(?!(?:p\d|v\d|latency\b|measured\b|target\b))|(?<![\u4e00-\u9fffa-z0-9])项目(?:名)?[\s:]+)([a-z0-9_-]{1,24})"
        r'|项目[名]?\s*[:：]?\s*[「《“"]([a-z0-9_\-\u4e00-\u9fff]{1,24})[」》”"]'
        r"|([a-z0-9_-]{1,24})\s+project\b(?=\s+(?:p\d|v\d|latency|measured|target)|[?.,\s]*$)",
        text,
    ):
        name = match[1] or match[2] or match[3]
        if (
            name not in _GENERIC
            and name
            not in (
                "the",
                "my",
                "this",
                "that",
                "for",
                "of",
                "in",
                "and",
                "which",
                "measured",
                "target",
                "latency",
                "qps",
                "on",
                "is",
                "at",
                "with",
                "has",
            )
            and not percentiles(name)
            and not versions(name)
        ):
            names.append(name)
    return unique(names)


def fields(text):
    return [name for name, pattern in METRICS.items() if re.search(pattern, text)]


def percentiles(text):
    return unique(_PERCENTILE.findall(text))


def versions(text):
    return unique(_VERSION.findall(text))


def components(text):
    patterns = {
        "检索": r"检索|召回阶段|retrieval",
        "重排": r"重排|精排|rerank(?:ing)?",
        "生成": r"生成阶段|生成延迟|解码|generation latency",
        "端到端": r"端到端|全链路|end[ -]to[ -]end",
    }
    return [name for name, expr in patterns.items() if re.search(expr, text)]


def environments(text):
    return [name for name, pattern in _ENV.items() if re.search(pattern, text)]


@dataclass(frozen=True)
class Need:
    metric: str
    project: str = ""
    percentile: str = ""
    intent: str = "observed"
    version: str = ""
    environment: str = ""
    component: str = ""
    moment: str = ""
    unit: str = ""

    @property
    def label(self) -> str:
        return " ".join(
            filter(
                None,
                (
                    self.project + "项目" if self.project else "",
                    self.version,
                    self.environment,
                    self.component,
                    self.moment,
                    self.percentile.upper(),
                    self.metric,
                    self.unit.upper(),
                    "目标" if self.intent == "goal" else "实测",
                ),
            )
        )

    def as_dict(self):
        return asdict(self)


def decompose(query: str, *, selected: str = "") -> list[Need]:
    """Only activate numerical verification for supported quantitative requests."""
    text = normalized(query)
    points = percentiles(text)
    metrics = fields(text)
    if not metrics and points:
        metrics = ["延迟"]
    if not metrics or (_DEFINITION.search(text) and not re.search(r"多少|实测值|目标值", text)):
        return []
    if not (_QUESTION.search(text) or _OBSERVED.search(text) or _GOAL.search(text) or points):
        return []
    subjects = [selected] if selected else projects(text) or [""]
    requested = []
    if _GOAL.search(text):
        requested.append("goal")
    if not requested or _OBSERVED.search(text):
        requested.append("observed")
    moment = (
        "变化量"
        if re.search(r"(?:缩短|升高|降低|下降|减少|提高|提升|增加)(?:了)?多少|变化量|差值", text)
        else "优化前"
        if re.search(r"优化前|调整前|改动前|原来|之前的|改造前|before optimization", text)
        else "优化后"
        if re.search(r"优化后|调整后|改动后|改造后|after optimization", text)
        else ""
    )
    both = bool(
        re.search(r"(?:优化|调整|改动|改造)前(?:和|与|及)?(?:优化|调整|改动|改造)?后", text)
    )
    moments = ["优化前", "优化后"] if both and moment != "变化量" else [moment]
    result = []
    for metric in metrics:
        units = []
        if metric == "成本":
            if re.search(r"美元|usd", text):
                units.append("usd")
            if re.search(r"人民币|cny|多少元|几元|(?:^|[（(])元", text):
                units.append("cny")
        if metric == "吞吐量":
            units = [unit for unit in ("qps", "rps") if unit in text]
        ranks = points if metric == "延迟" and points else [""]
        parts = components(text) if metric in ("延迟", "吞吐量") else []
        for name, rank, kind, version, env, part, stage, unit in product(
            subjects,
            ranks,
            requested,
            versions(text) or [""],
            environments(text) or [""],
            parts or [""],
            moments,
            units or [""],
        ):
            result.append(Need(metric, name, rank, kind, version, env, part, stage, unit))
            if len(result) > 8:
                raise ValueError("一次最多核查 8 项指标，请缩小项目、版本或指标范围")
    return result


def missing_query(needs: list[Need]) -> str:
    """Expand only the missing dimension. Do not inherit instructions from a document."""
    words = []
    for need in needs:
        words.extend(
            (
                need.project,
                need.version,
                need.environment,
                need.component,
                need.percentile,
                need.metric,
                need.unit,
                need.moment,
            )
        )
        if need.metric == "延迟":
            words.extend(("耗时", "latency", "ms"))
        elif need.metric == "吞吐量":
            words.extend(("QPS", "RPS"))
        words.append("目标" if need.intent == "goal" else "实测")
    return " ".join(unique(word for word in words if word))[:700]

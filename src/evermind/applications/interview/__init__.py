"""用可追溯资料出题，按可解释覆盖率反馈，复测严格绑定原题、原版本及岗位。"""

import re
from datetime import date
from sqlite3 import Connection

from evermind.applications.adaptive_learning import AdaptiveLearning
from evermind.applications.project_management import Projects
from evermind.knowledge import Knowledge
from evermind.memory import Memory
from evermind.memory.fields import text

from .rubric import grade, points


def _role_focus(role: str) -> tuple[str, str]:
    interests = (
        (("检索", "rag", "知识库"), "检索", "怎样衡量检索质量，区分召回和生成环节的错误？"),
        (("测试", "质量", "评估"), "测试", "怎样设计回归样例，避免只测成功路径？"),
        (("后端", "平台"), "幂等", "并发请求或服务重启后，怎样保证结果一致？"),
        (("agent", "智能体"), "", "哪些判断交给模型，哪些必须由程序校验？"),
    )
    for terms, keyword, prompt in interests:
        if any(term in role.casefold() for term in terms):
            return keyword, prompt
    return "", "你会如何向团队说明这个取舍？"


def _question(role: str, project: str, topic: str, evidence: str, context: dict | None) -> str:
    # 只使用本地题型，不把笔记正文或个人错答插入题干。
    prompts = (
        (("max_retries", "重试"), "默认重试行为是什么？怎样验证配置确实生效？"),
        (("rag", "检索"), "从问题到带出处的回答需要经过哪些步骤？如何检查依据？"),
        (("权限", "授权"), "模型提出的动作要满足什么条件？怎样验证拒绝路径？"),
        (("取消", "超时"), "失败时如何决定是否继续？请给出一个边界用例。"),
        (("事务", "幂等"), "重复提交会带来什么风险？怎样验证一致性？"),
    )
    detail = next(
        (prompt for terms, prompt in prompts if any(term in evidence.casefold() for term in terms)),
        "关键做法和取舍是什么？你如何验证？",
    )
    parts = [f"{role}岗位 · 请结合 {project} 解释「{topic}」。{detail}"]
    if context:
        parts.append(f"当前项目的目标是「{' '.join(context['goal'].split())[:90]}」。")
        if context["title"]:
            title = " ".join(context["title"].split())[:60]
            parts.append(f"请考虑阻塞任务 #{context['id']}「{title}」对方案的影响。")
    parts.append(f"岗位延伸（自评）　{_role_focus(role)[1]}")
    return "\n".join(parts)


class Interview:
    def __init__(self, db: Connection, kb: Knowledge):
        self.db = db
        self.kb = kb
        self.memory = Memory(db)
        self.adaptive = AdaptiveLearning(db)
        self.projects = Projects(db)
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_interviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ref TEXT NOT NULL REFERENCES kb_chunks(ref) ON DELETE CASCADE,
                role TEXT NOT NULL, project TEXT NOT NULL, topic TEXT NOT NULL,
                question TEXT NOT NULL, selection TEXT NOT NULL,
                retake INTEGER REFERENCES learn_interviews(id) ON DELETE CASCADE,
                followup INTEGER UNIQUE REFERENCES learn_interviews(id) ON DELETE CASCADE,
                asked_on TEXT NOT NULL, answered_on TEXT, answer TEXT, score INTEGER
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS learn_evidence ON learn_interviews(ref)")

    def _conflicts(self) -> set[str]:
        return {
            ref
            for claim in self.kb.claims()
            if claim["status"] == "conflict"
            for ref in claim["refs"]
        }

    def _eligible(self, ref: str) -> dict:
        row = self.kb.get(ref)
        if not row or row["kind"] not in {"note", "pdf"}:
            raise ValueError("参考原文已失效，请按当前资料重新出题")
        if ref in self._conflicts():
            raise ValueError("当前证据存在冲突，暂停出题或评分")
        return row

    def _practice(self, role: str, project: str, conflicts: set[str]) -> tuple[dict, dict]:
        # 每个主题只考虑最近一次独立作答。保留每份证据的最近练习次序以轮换题目。
        latest, seen = {}, {}
        rows = self.db.execute(
            """SELECT topic,score,ref FROM learn_interviews
               WHERE role=? AND project=? AND score IS NOT NULL AND followup IS NULL
               ORDER BY answered_on DESC,id DESC""",
            (role, project),
        )
        for rank, row in enumerate(rows):
            if row["ref"] not in conflicts:
                latest.setdefault(row["topic"], row)
                seen.setdefault(row["ref"], rank)
        weak = min(
            (r for r in latest.values() if r["score"] < 75), key=lambda r: r["score"], default=None
        )
        return dict(weak) if weak else {}, seen

    def _select(
        self, topic: str, role: str, project: str, context: dict | None
    ) -> tuple[str, str, str]:
        conflicts = self._conflicts()
        weak, seen = self._practice(role, project, conflicts)
        queries = (
            [("指定", topic)]
            if topic
            else [
                ("偏好", self.memory.get("focus")),
                ("批准策略", self.adaptive.current()["topic"]),
                ("薄弱项", weak["topic"] if weak else ""),
                ("学习目标", self.memory.get("goal")),
                ("项目目标", context["goal"][:120] if context else ""),
                ("岗位方向", _role_focus(role)[0]),
                ("可用资料", ""),
            ]
        )
        for reason, query in queries:
            if not query and reason != "可用资料":
                continue
            if reason == "薄弱项":
                return weak["ref"], query, reason
            pool = self.kb.search(query, limit=100)

            # 仅在已检索的候选中排序，优先匹配项目和岗位；同条件下轮换引用。
            def relevance(row):
                in_note = (row["title"] + " " + row["text"]).casefold()
                return (
                    project.casefold() in in_note,
                    role.casefold() in in_note,
                    row["ref"] not in seen,
                    seen.get(row["ref"], 0),
                    row["score"],
                )

            for row in sorted(pool, key=relevance, reverse=True):
                if row["kind"] not in {"note", "pdf"} or row["ref"] in conflicts:
                    continue
                if re.fullmatch(r"\s*#+\s+[^\n]+", row["text"]):
                    continue
                label = query if reason in ("指定", "偏好", "批准策略") else row["topic"]
                if not label or label == "其他":
                    label = row["title"][:100]
                if points(row["text"], label, project):
                    return row["ref"], label, reason
        raise ValueError("未找到可用评分证据。请导入相关笔记或 PDF，核对已有冲突")

    def _insert(
        self,
        ref: str,
        role: str,
        project: str,
        topic: str,
        question: str,
        selection: str,
        *,
        retake: int | None = None,
        followup: int | None = None,
    ) -> dict:
        with self.db:
            row = self.db.execute(
                """
                INSERT INTO learn_interviews
                (ref,role,project,topic,question,selection,retake,followup,asked_on)
                VALUES (?,?,?,?,?,?,?,?,?) RETURNING id,role,project,topic,question,ref,
                selection,retake,followup,asked_on""",
                (
                    ref,
                    role,
                    project,
                    topic,
                    question,
                    selection,
                    retake,
                    followup,
                    date.today().isoformat(),
                ),
            ).fetchone()
        return dict(row)

    def start(
        self, topic: str = "", role: str = "", project: str = "", *, retake: int | None = None
    ) -> dict:
        if retake is not None:
            if any([topic, role, project]):
                raise ValueError("复测沿用原题、岗位与项目，请勿同时指定新题目")
            prior = self._find(retake)
            if prior["score"] is None or prior["followup"] is not None:
                raise ValueError("请指定已作答的独立题目")
            self._eligible(prior["ref"])
            return self._insert(
                prior["ref"],
                prior["role"],
                prior["project"],
                prior["topic"],
                prior["question"],
                "原题复测",
                retake=retake,
            )
        role = text(role or self.memory.get("role", "Agent 开发"), 120)
        project = text(project or self.memory.get("project", "EverMind"), 120)
        context = self.projects.context(project)
        ref, label, reason = self._select(text(topic, 120) if topic else "", role, project, context)
        question = _question(role, project, label, self._eligible(ref)["text"], context)
        return self._insert(ref, role, project, label, question, reason)

    def _find(self, id: int) -> dict:
        row = self.db.execute("SELECT * FROM learn_interviews WHERE id=?", (id,)).fetchone()
        if not row:
            raise ValueError("找不到对应练习，来源可能已失效")
        return dict(row)

    def _assess(self, row: dict, source: dict, answer: str) -> dict:
        # 以本次补答和原答合计的覆盖率衡量追问。复测始终单独评分。
        original = self._find(row["followup"]) if row["followup"] else None
        prior = self._find(row["retake"]) if row["retake"] else original
        combined = original["answer"] + "\n" + answer if original else answer
        summary = grade(source["text"], row["topic"], row["project"], combined)
        gained, lost = [], []
        delta = None
        if prior:
            before = grade(source["text"], prior["topic"], prior["project"], prior["answer"])
            gained = [point for point in summary["matched"] if point in before["missing"]]
            lost = [point for point in before["matched"] if point in summary["missing"]]
            delta = summary["score"] - prior["score"]
            changes = [f"相对第 {prior['id']} 题独立作答 {delta:+} 个百分点"]
            if gained:
                changes.append("新增覆盖「" + "、".join(gained) + "」")
            if lost:
                changes.append("重新遗漏「" + "、".join(lost) + "」，优先复习")
            summary["feedback"] += "\n" + "，".join(changes) + "。"
        return {
            **summary,
            "ref": row["ref"],
            "source": source["source"],
            "locator": source["locator"],
            "basis": "追问与原答合计" if original else "独立作答",
            "evidence": source["text"][:240],
            "previous_score": prior["score"] if prior else None,
            "delta": delta,
            "gained": gained,
            "lost": lost,
        }

    def answer(self, id: int, answer: str) -> dict:
        answer = text(answer, 8000)
        with self.db:
            # 获得写锁后再检查当前证据，避免评分间隙知识版本切换。
            if not self.db.in_transaction:
                self.db.execute("BEGIN IMMEDIATE")
            row = self._find(id)
            if row["answer"] is not None and row["answer"] != answer:
                raise ValueError("本题已作答，请按原题复测")
            result = self._assess(row, self._eligible(row["ref"]), answer)
            if row["answer"] is None:
                self.db.execute(
                    "UPDATE learn_interviews SET score=?,answer=?,answered_on=? WHERE id=?",
                    (result["score"], answer, date.today().isoformat(), id),
                )
        return {"id": id, **result}

    def followup(self, id: int) -> dict:
        row = self._find(id)
        if row["score"] is None or row["followup"] is not None:
            raise ValueError("请先完成独立作答，每题支持一次追问")
        prompt = self._assess(row, self._eligible(row["ref"]), row["answer"])["follow_up"]
        previous = self.db.execute(
            "SELECT id FROM learn_interviews WHERE followup=?", (id,)
        ).fetchone()
        if previous:
            return self.review(previous["id"])
        return self._insert(
            row["ref"], row["role"], row["project"], row["topic"], prompt, "按作答追问", followup=id
        )

    def review(self, id: int) -> dict:
        row = self._find(id)
        source = self._eligible(row["ref"])
        if row["answer"] is None:
            return row
        return {**row, **self._assess(row, source, row["answer"])}

    def history(self) -> list[dict]:
        rows = self.db.execute("""
            SELECT id,ref,topic,role,project,asked_on,answered_on,score,retake,followup,selection
            FROM learn_interviews ORDER BY id DESC
        """)
        conflicts = self._conflicts()
        return [{**dict(row), "conflict": row["ref"] in conflicts} for row in rows]

    def prune(self) -> int:
        """外键在知识库删除引用时同步处理。此入口可清理历史孤立行。"""
        with self.db:
            return self.db.execute(
                "DELETE FROM learn_interviews WHERE ref NOT IN (SELECT ref FROM kb_chunks)"
            ).rowcount

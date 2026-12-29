"""每日学习回顾。按来源日期完整枚举，显式区分自述、记录、讨论和评分。"""

import re
from collections import Counter
from sqlite3 import Connection
from typing import Protocol

from evermind.knowledge import Knowledge
from evermind.memory import BUILTINS, Memory
from evermind.memory.fields import calendar_day, text


class DaySource(Protocol):
    def on_day(self, day: str) -> list[dict]: ...


def _category(row: dict) -> str | None:
    if row["kind"] == "chat":
        return {"user": "本人讨论", "assistant": "AI 解释", "tool": "工具反馈"}.get(row["role"])
    return {"git": "Git 提交记录", "pdf": "阅读材料", "note": "学习笔记"}.get(row["kind"])


def _line(value: str, limit: int = 200) -> str:
    short = " ".join(value.split())
    if len(short) > limit:
        short = short[:limit] + "…"
    # 输入资料只能作引文，避免把外部图片链接升级为自动网络请求。
    return re.sub(r"([\\\[\]*_<>|])", r"\\\1", short)


class LearningReview:
    def __init__(
        self, kb: Knowledge, sessions: DaySource | None = None, db: Connection | None = None
    ):
        self.kb = kb
        self.sessions = sessions
        self.db = db if db is not None else kb.db
        self.memory = Memory(self.db)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS learn_practice (
                id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT NOT NULL, action TEXT NOT NULL,
                result TEXT NOT NULL, status TEXT NOT NULL,
                evidence TEXT REFERENCES kb_chunks(ref) ON DELETE CASCADE
            )
        """)
        self.db.execute("CREATE INDEX IF NOT EXISTS learn_practice_day ON learn_practice(day)")

    def record(
        self, day: str, action: str, result: str, *, evidence: str = "", status: str = "practice"
    ) -> dict:
        """手动登记，不解释命令，不把本人自报标为系统已核实。"""
        if status not in {"practice", "pass", "fail"}:
            raise ValueError("status 应为 practice、pass 或 fail")
        if evidence and not self.kb.get(evidence):
            raise ValueError("无效的知识引用")
        with self.db:
            row = self.db.execute(
                """
                INSERT INTO learn_practice(day,action,result,status,evidence)
                VALUES(?,?,?,?,?) RETURNING *""",
                (calendar_day(day), text(action), text(result), status, evidence or None),
            ).fetchone()
        return {**dict(row), "ref": f"practice-{row['id']}"}

    def _practice(self, day: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM learn_practice WHERE day=? ORDER BY id", (day,))
        mapping = {"practice": "本人登记的操作", "pass": "自报验证通过", "fail": "自报验证失败"}
        return [
            {
                "day": day,
                "category": mapping[row["status"]],
                "source": "本人登记",
                "locator": row["evidence"] or "无附加引用",
                "ref": f"practice-{row['id']}",
                "kind": "practice",
                "role": "user",
                "text": f"{row['action']} → {row['result']}",
            }
            for row in rows
        ]

    def _assessments(self, day: str) -> list[dict]:
        if not self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='learn_interviews'"
        ).fetchone():
            return []
        records = self.db.execute(
            """
            SELECT i.id,i.topic,i.project,i.role,i.ref,i.score,i.followup,i.retake,
                   previous.score AS previous_score FROM learn_interviews i
            JOIN kb_chunks k ON k.ref=i.ref
            LEFT JOIN learn_interviews previous ON previous.id=i.retake
            WHERE i.answered_on=? ORDER BY i.id""",
            (day,),
        ).fetchall()
        if not records:
            return []
        conflicts = {
            ref for c in self.kb.claims() if c["status"] == "conflict" for ref in c["refs"]
        }
        result = []
        for row in records:
            mode = "追问合计" if row["followup"] else "独立作答"
            conflict = row["ref"] in conflicts
            score = "来源出现冲突，需复核" if conflict else f"要点覆盖 {row['score']}%（词项匹配）"
            if row["retake"] and not conflict:
                diff = row["score"] - row["previous_score"]
                score += f"，复测比第 {row['retake']} 题 {diff:+} 个百分点"
            result.append(
                {
                    "category": "待复核练习" if conflict else "本地面试评分",
                    "day": day,
                    "ref": f"interview-{row['id']}",
                    "source": "面试练习",
                    "kind": "interview",
                    "role": "system",
                    "locator": row["ref"],
                    "text": f"{row['topic']} · {mode} · {score} · {row['project']} · {row['role']}",
                    "independent": row["followup"] is None,
                    "score": None if conflict else row["score"],
                    "topic": row["topic"],
                    "project": row["project"],
                    "target_role": row["role"],
                    "interview_id": row["id"],
                }
            )
        return result

    def events(self, day: str) -> list[dict]:
        rows = self.kb.on_day(calendar_day(day))
        if self.sessions is not None:
            live = self.sessions.on_day(day)
            # 同一天里，显式收录的本地会话与运行日志一一抵消。保留同问题的多次作答。
            copies = Counter(
                (f"session:{r['source']}", r["role"], r["text"]) for r in live if r["day"] == day
            )
            unique = []
            for row in rows:
                key = (row["source"], row["role"], row["text"])
                if copies[key] and row["kind"] == "chat":
                    copies[key] -= 1
                else:
                    unique.append(row)
            rows = [*unique, *live]
        result = []
        seen = set()
        for row in rows:
            if row["day"] != day or row["ref"] in seen:
                continue
            category = _category(row)
            if category:
                seen.add(row["ref"])
                result.append({**row, "category": category})
        return [*result, *self._practice(day), *self._assessments(day)]

    def report(self, day: str, *, corrected: bool = False) -> str:
        rows = self.events(day)
        out = [f"# 学习回顾 · {day}"]
        # 偏好变更只提供背景，不并入学习活动或评分，也不展示私人自定义记忆。
        labels = BUILTINS
        changes = [
            f"{labels[m['key']]} v{m['version']}"
            for m in self.memory.history(day=day)
            if m["key"] in labels
        ]
        if changes:
            out.append("当日偏好变更（仅供回看）　" + "、".join(changes))
        if corrected:
            out.append("偏好修订对照（仅按今天所知重看，学习事件保持原有范围）")
            corrections = 0
            for key, label in labels.items():
                pair = self.memory.compare(key, day)
                if pair["changed"]:
                    corrections += 1
                    old, new = pair["then"], pair["revised"]
                    before = _line(old["value"]) if old and old["value"] else "未设置"
                    after = _line(new["value"]) if new and new["value"] else "已撤销"
                    out.append(
                        f"{label}　当时 {before} → 修订后 {after}"
                        f"（{new['day']} 登记，v{new['version']}）"
                    )
            if not corrections:
                out.append("当天有效的内置偏好没有后续修订。")
        if not rows:
            return "\n\n".join([*out, "当天没有可用的学习记录，无法判断学习进度。"])
        groups = {}
        for row in rows:
            groups.setdefault(row["category"], []).append(row)
        detail = self.memory.get("detail", "normal", as_of=day)
        limit = {"brief": 60, "normal": 180, "full": 1000}[detail]
        goal = (
            self.memory.get("goal", valid_on=day)
            if corrected
            else self.memory.get("goal", as_of=day)
        )
        if goal:
            out.append(f"当日学习目标　{_line(goal)}")
        out.append(" · ".join(f"{name} {len(items)} 条" for name, items in groups.items()))
        topics = {}
        for row in rows:
            if row["kind"] in {"note", "pdf"} and row.get("topic") not in (None, "", "其他"):
                topics.setdefault(row["topic"], row["ref"])
        if topics:
            samples = [f"{_line(topic)}〔{ref}〕" for topic, ref in topics.items()]
            out.append("资料涉及　" + "、".join(samples))
        for name, items in groups.items():
            out.append(f"## {name}")
            for row in items:
                out.append(
                    f"- {_line(row['text'], limit)} 〔{_line(row['ref'])} · "
                    f"{_line(row['source'])} · {_line(row['locator'])}〕"
                )
        out.append("## 证据边界与复习建议")
        out.append("笔记日期和提交仅表明存在相应记录。自报与自动评分均不能单独证明已掌握。")
        if "自报验证失败" in groups:
            sample = groups["自报验证失败"][0]
            out.append(f"优先复查失败原因并补一次验证记录〔{sample['ref']}〕。")
        elif "待复核练习" in groups:
            sample = groups["待复核练习"][0]
            out.append(f"先核查相互矛盾的依据，再考虑用这道题复测〔{sample['ref']}〕。")
        elif "本地面试评分" not in groups:
            out.append("当天没有本地面试评分。可结合上述材料做一次不看答案的复述。")
        else:
            latest = {
                (r["project"], r["target_role"], r["topic"]): r
                for r in groups["本地面试评分"]
                if r["independent"]
            }
            weak = min(latest.values(), key=lambda r: r["score"], default=None)
            if weak and weak["score"] < 75:
                out.append(
                    f"优先复习「{_line(weak['topic'])}」的遗漏要点〔{weak['ref']}〕，"
                    f"再用 `evermind interview retake {weak['interview_id']}` 独立复测。"
                )
            else:
                out.append("对照评分中的遗漏要点，回查原文后复测。")
        return "\n\n".join(out)

    def prune(self) -> int:
        with self.db:
            removed = self.db.execute("""DELETE FROM learn_practice
                WHERE evidence IS NOT NULL AND evidence NOT IN (SELECT ref FROM kb_chunks)""")
            return removed.rowcount

"""显式反馈驱动的有限策略优化。策略只影响模拟面试的默认选题。"""

import json
from collections import defaultdict
from sqlite3 import Connection
from statistics import mean

from evermind.memory.fields import text


class AdaptiveLearning:
    def __init__(self, db: Connection):
        self.db = db
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_feedback (
                id INTEGER PRIMARY KEY, topic TEXT NOT NULL,
                useful INTEGER NOT NULL CHECK(useful IN (0,1)), note TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_proposals (
                id INTEGER PRIMARY KEY, topic TEXT NOT NULL, metrics TEXT NOT NULL,
                status TEXT NOT NULL, feedback_version INTEGER NOT NULL,
                policy_version INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_policy (
                version INTEGER PRIMARY KEY, topic TEXT NOT NULL,
                proposal_id INTEGER REFERENCES learn_proposals(id),
                parent INTEGER NOT NULL, action TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

    def feedback(self, topic: str, useful: bool, note: str = "") -> dict:
        if type(useful) is not bool:
            raise ValueError("请明确反馈有用或无用")
        with self.db:
            row = self.db.execute(
                """INSERT INTO learn_feedback(topic,useful,note)
                   VALUES(?,?,?) RETURNING *""",
                (text(topic, 120), useful, text(note) if note else ""),
            ).fetchone()
        return dict(row)

    def feedback_history(self) -> list[dict]:
        return [dict(row) for row in self.db.execute("SELECT * FROM learn_feedback ORDER BY id")]

    def current(self) -> dict:
        return self._policy(None)

    def _policy(self, version: int | None) -> dict:
        row = self.db.execute(
            """SELECT * FROM learn_policy WHERE ? IS NULL OR version=?
               ORDER BY version DESC LIMIT 1""",
            (version, version),
        ).fetchone()
        return (
            dict(row)
            if row
            else {"version": 0, "topic": "", "proposal_id": None, "parent": 0, "action": "default"}
        )

    def propose(self) -> dict:
        """仅使用训练部分选主题。保留同一主题最后一条反馈评估，有收益才允许申请。"""
        policy = self.current()
        feedback = self.db.execute(
            "SELECT id,topic,useful FROM learn_feedback ORDER BY id"
        ).fetchall()
        groups = defaultdict(list)
        for item in feedback:
            groups[item["topic"]].append(item["useful"])
        split = {t: rows for t, rows in groups.items() if len(rows) >= 2}
        if len(split) < 2:
            raise ValueError("至少两个主题各积累两条反馈后才能离线比较")
        # 拉普拉斯平滑，减少单一正反馈就压过长期有效主题的情况。
        train = {t: (sum(rows[:-1]) + 1) / (len(rows) + 1) for t, rows in split.items()}
        held = {t: rows[-1] for t, rows in split.items()}
        candidate = max(train, key=train.get)
        baseline = held.get(policy["topic"], mean(held.values()))
        better = held[candidate] > baseline and train[candidate] > 0.5
        metrics = {
            "metric": "保留样本有用率（每主题最后一次）",
            "baseline": baseline,
            "candidate": held[candidate],
            "baseline_kind": "active" if policy["topic"] in held else "uniform",
            "training_samples": sum(len(rows) - 1 for rows in split.values()),
            "held_out_samples": len(held),
            "smoothed_training_rate": train[candidate],
        }
        with self.db:
            row = self.db.execute(
                """INSERT INTO learn_proposals
                   (topic,metrics,status,feedback_version,policy_version)
                   VALUES(?,?,?,?,?) RETURNING *""",
                (
                    candidate,
                    json.dumps(metrics, ensure_ascii=False),
                    "eligible" if better else "rejected",
                    feedback[-1]["id"],
                    policy["version"],
                ),
            ).fetchone()
        return {**dict(row), "metrics": metrics}

    def apply(self, id: int, *, confirmed: bool = False) -> dict:
        if confirmed is not True:
            raise ValueError("须本人明确确认才能应用选题策略")
        # 审批和当前水位在同一 SQL 中检查，新增反馈与并发应用都会使旧候选失效。
        with self.db:
            row = self.db.execute(
                """INSERT INTO learn_policy(topic,proposal_id,parent,action)
                   SELECT topic,id,policy_version,'apply' FROM learn_proposals
                   WHERE id=? AND status='eligible'
                   AND feedback_version=(SELECT MAX(id) FROM learn_feedback)
                   AND policy_version=(SELECT COALESCE(MAX(version),0) FROM learn_policy)
                   RETURNING *""",
                (id,),
            ).fetchone()
            if not row:
                raise ValueError("候选不存在、未通过评估或版本已过期，请重新评估")
            self.db.execute("UPDATE learn_proposals SET status='applied' WHERE id=?", (id,))
        return dict(row)

    def rollback(self) -> dict:
        policy = self.current()
        if not policy["proposal_id"]:
            raise ValueError("当前已经使用默认选题策略")
        previous = self._policy(policy["parent"])
        with self.db:
            row = self.db.execute(
                """INSERT INTO learn_policy(topic,proposal_id,parent,action)
                SELECT ?,?,?,'rollback' WHERE (SELECT MAX(version) FROM learn_policy)=?
                RETURNING *""",
                (previous["topic"], previous["proposal_id"], previous["parent"], policy["version"]),
            ).fetchone()
            if not row:
                raise ValueError("策略已更新，请重新查看后再回滚")
        return dict(row)

    def history(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM learn_proposals ORDER BY id")
        return [{**dict(row), "metrics": json.loads(row["metrics"])} for row in rows]

    def revisions(self) -> list[dict]:
        return [dict(row) for row in self.db.execute("SELECT * FROM learn_policy ORDER BY version")]

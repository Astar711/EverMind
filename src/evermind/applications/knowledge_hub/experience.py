"""Derive a narrow fallback from a correction, then test on two unseen local sources."""

import json

from evermind.applications.personal_research import follow_up
from evermind.skills.experience import ExperienceStore, contains, eligible, term, valid_alias


class Experiences(ExperienceStore):
    def __init__(self, assistant):
        super().__init__(assistant.journal.db)
        self.assistant = assistant

    def propose(self, miss, fix, proof):
        with self.edit():
            journal = self.assistant.journal
            first, second = journal.load(miss), journal.load(fix)
            if (
                first["session"] != second["session"]
                or first["status"] != "completed"
                or second["status"] != "completed"
                or miss == fix
                or not self.db.execute(
                    """SELECT 1 FROM runs a,runs b
                    WHERE a.id=? AND b.id=? AND a.rowid<b.rowid""",
                    (miss, fix),
                ).fetchone()
            ):
                raise ValueError("请选择同一会话中按顺序完成的失败提问和成功纠正")
            old, new = first["state"], second["state"]
            if any(
                not eligible(s)
                or s.get("used_experience")
                or s.get("stop_reason")
                or s["request"]["question"] != s["question"]
                for s in (old, new)
            ):
                raise ValueError("仅支持无筛选、未使用经验的本地 auto 概念问答")
            topic, target = term(old["question"]), term(new["question"])
            if not valid_alias(topic, target):
                raise ValueError("仅支持从英文缩写到中文术语的完整概念问答")
            answer = self.assistant.result(fix)
            if (
                old["refs"]
                or self.assistant.result(miss)["quality"] != "unknown"
                or answer["quality"] != "extractive"
                or not any(
                    r["ref"] == proof
                    and r["kind"] in ("note", "pdf")
                    and contains(target, r["quote"])
                    for r in answer["citations"]
                )
            ):
                raise ValueError("首次须确实缺证，纠正须选取含完整术语的有效笔记或 PDF 引用")
            cur = self.db.execute(
                """INSERT INTO xp_proposals(topic,target,miss,fix,proof)
                VALUES(?,?,?,?,?) ON CONFLICT(miss,fix,proof) DO NOTHING""",
                (topic, target, miss, fix, proof),
            )
            if cur.rowcount:
                self.event(cur.lastrowid, "propose")
                version = cur.lastrowid
            else:
                version = self.db.execute(
                    "SELECT id FROM xp_proposals WHERE miss=? AND fix=? AND proof=?",
                    (miss, fix, proof),
                ).fetchone()[0]
            return self.show(version)

    def plan(self, state):
        if eligible(state) and (mapping := self.lookup(term(state["question"]))):
            # Do not persist expanded terms in the checkpoint or trace.
            state["experience"] = {"id": mapping["id"], "approval": mapping["approval"]}

    def resolve(self, state):
        stamp = state.get("experience")
        if stamp and eligible(state):
            mapping = self.lookup(term(state["question"]))
            if mapping and all(mapping[k] == stamp[k] for k in ("id", "approval")):
                return mapping["target"]
        return None

    def require(self, state):
        target = self.resolve(state)
        if not target:
            raise ValueError("已用经验的授权或依据发生变化，请重新提问")
        return target

    def _probe(self, question, source, target):
        # Evaluate actual retrieval + verification only. No new runs, agent tools or writes.
        def candidates(q):
            return [
                r["ref"] for r in self.assistant.kb.search(q, source=source, mode="hybrid", limit=8)
            ]

        first = candidates(question)
        state = dict(verification_query=question, candidates=first, limit=5, detail="normal")
        direct = self.assistant._verify(state)
        if direct:
            return direct, direct
        state["candidates"] = candidates(follow_up(question)) + first
        control = self.assistant._verify(state)
        treatment = self.assistant._verify(
            {**state, "candidates": candidates(target)}, alias=target
        )
        return control, treatment

    def evaluate(self, version, positive, negative):
        """Two distinct documents, plus a different prompt from the training example."""
        with self.edit():
            item = self.show(version)
            if item["active"]:
                raise ValueError("重新评估前请停用当前版本")
            examples = [self.assistant.kb.get(ref) for ref in (item["proof"], positive, negative)]
            if any(not r or r["kind"] not in ("note", "pdf") for r in examples):
                raise ValueError("测试需要当前可见的笔记或 PDF 引用")
            sources = [r["source_id"] for r in examples]
            distinct = self.db.execute(
                """SELECT count(DISTINCT digest) FROM kb_sources
                WHERE source_id IN (?,?,?)""",
                sources,
            ).fetchone()[0]
            texts = {r["text"].strip().casefold() for r in examples}
            if distinct != 3 or len(texts) != 3:
                raise ValueError("训练、正例和反例必须来自三份内容不同的独立资料")
            old_sources = {
                r["source_id"]
                for run in (item["miss"], item["fix"])
                for step in self.assistant.journal.trace(run)
                for role in step.get("roles", [])
                if isinstance(role, dict)
                for ref in role.get("refs", [])
                if (r := self.assistant.kb.get(ref))
            }
            if old_sources.intersection(sources[1:]):
                raise ValueError("测试资料出现在提炼经验的检索轨迹中，请留出未见过的资料")
            if not contains(item["target"], examples[1]["text"]):
                raise ValueError("正例引用中缺少中文术语")
            topic = item["topic"]
            original = self.assistant.journal.load(item["miss"])["state"]["question"]
            question = next(
                q
                for q in (f"什么是{topic}？", f"解释{topic}")
                if q.casefold() != original.casefold()
            )
            scores = []
            for label, source, expected in (
                ("positive", sources[1], [positive]),
                ("negative", sources[2], []),
            ):
                before, after = self._probe(question, source, item["target"])
                scores.append(
                    dict(
                        case=label,
                        before=before == expected,
                        after=after == expected,
                        old_count=len(before),
                        new_count=len(after),
                    )
                )
            passed = (
                all(s["after"] for s in scores) and not scores[0]["before"] and scores[1]["before"]
            )
            self.db.execute(
                """INSERT INTO xp_tests VALUES(?,?,?,?,?)
                ON CONFLICT(proposal) DO UPDATE SET positive=excluded.positive,
                  negative=excluded.negative, passed=excluded.passed, scores=excluded.scores""",
                (version, positive, negative, int(passed), json.dumps(scores)),
            )
            self.event(version, "pass" if passed else "fail")
            return self.show(version)

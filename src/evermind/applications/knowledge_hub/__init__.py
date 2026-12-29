"""A resumable research graph. The journal owns durable boundaries, Core owns each role."""

import asyncio
import re
from datetime import date
from uuid import uuid4

from evermind.applications.personal_research import describe, follow_up, missing_channels
from evermind.capabilities.roles import run_role
from evermind.memory import Memory
from evermind.skills import Skills
from evermind.skills.experience import contains
from evermind.storage.journal import Journal
from evermind.storage.readers import read_index

from .evidence import WIDTH, compact, excerpt, fuse, overlap, render, supports_field
from .experience import Experiences
from .requirements import Need, decompose, missing_query, normalized
from .routing import actions, assign, remaining_tools, validate
from .verification import assess, choices, mentions_project, render_findings, supported_refs


class Assistant:
    def __init__(self, db, kb, monitor=None):
        self.kb = kb
        self.monitor = monitor
        self.journal = Journal(db)
        self.memory = Memory(db)
        self.skills = Skills(db)
        self.experience = Experiences(self)

    def get(self, ref):
        if ref.startswith("news-"):
            return self.monitor.get(ref) if self.monitor else None
        return self.kb.get(ref)

    def _skill(self, state):
        req = state["request"]
        if not req["skill"]:
            return None
        skill = self.skills.load(req["skill"])
        if req.get("manifest") != skill.model_dump():
            raise ValueError("技能配置已变更，请重新创建任务")
        return skill

    def _plan(self, state, session):
        prior = next(
            (
                self.journal.load(row["id"])["state"]["question"]
                for row in self.journal.list(session)
                if row["status"] == "completed"
            ),
            "",
        )
        skill = self._skill(state)
        state["query"] = compact(state["question"], prior)
        state["needs"] = [n.as_dict() for n in decompose(state["query"])]
        state["detail"] = skill.detail if skill else self.memory.get("detail", "normal")
        state["limit"] = (
            skill.limit if skill else {"brief": 2, "normal": 5, "full": 8}[state["detail"]]
        )
        reason = assign(state, skill, remaining_tools(state))
        self.experience.plan(state)
        state["attempt"] = 0
        state["candidates"] = []
        state["refs"] = []
        return {
            "roles": state["routes"],
            "strategy": reason,
            "remaining": remaining_tools(state),
            "context_compacted": state["query"] != state["question"],
            "requirements": len(state["needs"]),
        }

    async def _collect(self, state):
        req = state["request"]
        path = self.journal.db.execute("PRAGMA database_list").fetchone()["file"]

        async def run(job):
            route = job.route

            async def lookup(query):
                if route == "public":
                    rows = self.monitor.search(query, limit=8) if self.monitor else []
                else:
                    options = dict(
                        mode=route,
                        limit=8,
                        source=req["source"],
                        since=req["since"],
                        until=req["until"],
                    )
                    if job.focus:
                        options["project"] = state["needs"][job.focus[0]]["project"]
                    rows = (
                        await asyncio.to_thread(read_index, path, query, options)
                        if path
                        else self.kb.search(query, **options)
                    )
                if job.focus:
                    project = state["needs"][job.focus[0]]["project"]
                    rows = [r for r in rows if mentions_project(r["text"], project)]
                return [r["ref"] for r in rows[:8]]

            query = (
                self.experience.require(state)
                if state.get("used_experience")
                else job.prompt(state)
            )
            result = await run_role(route, query, lookup)
            if job.focus:
                result["requirements"] = list(job.focus)
            return result

        roles = await asyncio.gather(*(run(job) for job in actions(state)))
        if all(r["status"] == "failed" for r in roles):
            raise ValueError("全部检索操作失败，修复后可以恢复")
        existing = [] if state.get("used_experience") else state["candidates"]
        state["candidates"] = fuse([r["refs"] for r in roles] + [existing])[:24]
        state["failed_routes"] = sorted(
            {
                *state.get("failed_routes", []),
                *(r["role"] for r in roles if r["status"] == "failed"),
            }
        )
        return {"roles": roles, "candidates": len(state["candidates"])}

    def _options(self, state):
        if not state.get("needs") or state.get("clarified"):
            return []
        needs = [Need(**item) for item in state["needs"]]
        if any(n.project for n in needs):
            return []
        rows = [row for ref in state["candidates"] if (row := self.get(ref))]
        return choices(needs, rows)

    @staticmethod
    def _unresolved(state, reason):
        state.update(refs=[], stop_reason=reason)
        state.pop("checks", None)

    @staticmethod
    def _resolve(state, choice):
        state["clarified"] = True
        state["needs"] = [n | {"project": choice} for n in state["needs"]]
        state["query"] = f"{choice}项目 {state['query']}"[:1000]

    def _verify(self, state, *, alias=""):
        if state.get("needs"):
            needs = [Need(**n) for n in state["needs"]]
            rows = [r for ref in state["candidates"] if (r := self.get(ref))]
            state["checks"] = assess(needs, rows, state["limit"], state["detail"])
            return supported_refs(state["checks"])
        if state.get("used_experience"):
            alias = self.experience.require(state)
        query = alias or state["verification_query"]
        width = WIDTH[state["detail"]]
        public = []
        local = []
        for ref in state["candidates"]:
            row = self.get(ref)
            if not row:
                continue
            if row["kind"] in ("note", "pdf") and re.fullmatch(
                r"\s*#+\s+[^\n]{1,100}", row["text"]
            ):
                continue
            quote = excerpt(query, row["text"], width)
            if alias and (row["kind"] not in ("note", "pdf") or not contains(alias, quote)):
                continue
            score = overlap(query, quote)
            if not score or not supports_field(query, quote):
                continue
            (public if ref.startswith("news-") else local).append((score, ref))

        def strongest(matches):
            # Compare within a channel, so a detailed note cannot silence a brief public update.
            best = max((score for score, _ in matches), default=0)
            return [ref for score, ref in sorted(matches, key=lambda v: -v[0]) if score * 2 >= best]

        local, public = strongest(local), strongest(public)
        # Preserve both channels for deep research when both have hits.
        return (local[:1] + public[:1] + local[1:] + public[1:])[: state["limit"]]

    async def _review(self, state):
        if state.get("reviewer", state["request"]["team"]):
            role = await run_role(
                "reviewer", state["query"], lambda _: self._verify(state), reviewer=True
            )
            if role["status"] == "failed":
                raise ValueError("复核失败，本次不交付未经复核的证据")
            state["refs"] = role["refs"]
            roles = [role]
        else:
            state["refs"] = self._verify(state)
            roles = []
        return {"roles": roles, "accepted": len(state["refs"]), "checks": state.get("checks", [])}

    @staticmethod
    def _gaps(state):
        return [
            Need(**item)
            for item, check in zip(state.get("needs", []), state.get("checks", []), strict=True)
            if check["status"] == "unknown"
        ]

    def _replan(self, state):
        # Broaden the retrieval question, never broaden the user's source/time permissions.
        gaps = self._gaps(state)
        state["query"] = missing_query(gaps) if gaps else follow_up(state["query"])
        missing = missing_channels(state["refs"])
        skill = self._skill(state)
        state["routes"] = [skill.mode if skill else "hybrid"] if gaps or "local" in missing else []
        if state["request"]["deep"] and (gaps or "public" in missing):
            state["routes"].append("public")
        state.pop("assignments", None)
        state["attempt"] += 1
        info = {"reason": "insufficient_evidence", "roles": state["routes"]}
        if not state["refs"] and self.experience.resolve(state):
            state["used_experience"] = True
            info.update(reason="validated_alias", experience=state["experience"]["id"])
        return info

    async def ask(
        self,
        question,
        *,
        session="default",
        team=True,
        deep=False,
        mode=None,
        tool_budget=20,
        interactive=True,
        skill="",
        key=None,
        source=None,
        since=None,
        until=None,
        pause_after="",
    ):
        question = self._check_query(question)
        if mode is None:
            mode = "team" if team else "single"
        validate(mode, tool_budget, deep)
        team = mode != "single"
        if not session.strip() or len(session) > 100:
            raise ValueError("会话名应当为 1–100 字符")
        if key is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", key):
            raise ValueError("请求编号请使用字母、数字、短横线或下划线")
        self._check_pause(pause_after)
        decompose(question)  # Reject an oversized request before creating a durable run.
        manifest = self.skills.load(skill).model_dump() if skill else None
        if deep and (source or since or until):
            raise ValueError("带筛选条件时请使用本地问答，研究任务会同时检索公开订阅")
        if source is not None:
            source = self.kb.resolve_source(source)
            if not source:
                raise ValueError("找不到指定来源")
        since = date.fromisoformat(since).isoformat() if since else None
        until = date.fromisoformat(until).isoformat() if until else None
        if since and until and since > until:
            raise ValueError("起始日期不可晚于结束日期")
        request = dict(
            question=question,
            team=team,
            deep=deep,
            skill=skill,
            manifest=manifest,
            source=source,
            since=since,
            until=until,
        )
        # Leave default request keys unchanged for in-flight v1 request IDs.
        if mode == "auto":
            request["mode"] = mode
        if tool_budget != 20:
            request["tool_budget"] = tool_budget
        if not interactive:
            request["interactive"] = False
        row = self.journal.create(
            session, dict(question=question, request=request), key or uuid4().hex
        )
        if row["status"] in ("completed", "paused", "cancelled"):
            return self.result(row["id"])
        return await self.resume(row["id"], pause_after=pause_after)

    @staticmethod
    def _check_query(query):
        if not 1 <= len(query.strip()) <= 700:
            raise ValueError("问题应当为 1–700 个字符")
        return query.strip()

    @staticmethod
    def _check_pause(stage):
        if stage not in ("", "plan", "collect", "review", "replan"):
            raise ValueError("可在 plan、collect、review、replan 后暂停")

    async def resume(self, key, *, steer="", pause_after="", clarify="", decline=False):
        from langgraph.graph import END, START, StateGraph
        from langsmith import tracing_context

        self._check_pause(pause_after)
        if steer:
            steer = self._check_query(steer)
        row = self.journal.load(key)
        if type(decline) is not bool or not isinstance(clarify, str):
            raise ValueError("无效的澄清选择")
        if sum(bool(item) for item in (steer, clarify, decline)) > 1:
            raise ValueError("澄清、跳过和重新指定问题只能选择一种")
        if steer and row["status"] in ("paused", "failed", "ready"):
            # A rejected replacement must leave an answerable clarification intact.
            proposal = {
                "request": row["state"]["request"],
                "question": steer,
                "reserved": self.journal.reserved(key),
            }
            self._plan(proposal, row["session"])
        if row["stage"] == "clarify" and not steer:
            if not clarify and not decline:
                return self.result(key)
            if clarify:
                clarify = normalized(clarify.strip())
                if clarify not in self._options(row["state"]):
                    raise ValueError("只能选择仍有效的项目，或跳过本次澄清")
        elif clarify or decline:
            raise ValueError("当前步骤未等待澄清")
        if row["status"] == "completed" and not steer:
            return self.result(key)
        token = self.journal.acquire(key)
        try:
            row = self.journal.load(key)
            session = row["session"]
            state = row["state"]
            stage = row["stage"]
            state["reserved"] = self.journal.reserved(key)
            self._skill(state)
            if (clarify or decline) and stage != "clarify":
                raise ValueError("澄清步骤已变更，请重新查看本次任务")
            if stage == "clarify" and not steer:
                if clarify and clarify not in self._options(state):
                    raise ValueError("可选项目已变更，请重新查看本次任务")
                if clarify:
                    self._resolve(state, clarify)
                    stage = "review"
                else:
                    self._unresolved(state, "declined")
                    stage = "publish"
                self.journal.save(
                    key, token, state, stage, {"node": "clarify", "answered": bool(clarify)}
                )
            if steer:
                if row["stage"] == "clarify" and not remaining_tools(state):
                    raise ValueError("剩余预算不足，请继续原问题或新建任务")
                state = {
                    "question": steer,
                    "request": state["request"],
                    "reserved": state["reserved"],
                }
                stage = "plan"
                self.journal.save(
                    key, token, state, stage, {"node": "steer", "discarded_earlier_refs": True}
                )
            # LangGraph controls transitions. A successful boundary includes the new state
            # and its redacted diagnostics in one SQLite transaction.
            graph = StateGraph(dict)

            def node(name):
                async def advance(frame):
                    current = frame["state"].copy()
                    self._skill(current)
                    if current.get("used_experience"):
                        self.experience.require(current)
                    if name == "plan":
                        info = self._plan(current, session)
                        current["verification_query"] = current["query"]
                        target = "collect"
                    elif name == "collect":
                        current["reserved"] = self.journal.reserve(
                            key, token, 2 * len(current["routes"])
                        )
                        info = await self._collect(current)
                        target = "review"
                        options = self._options(current)
                        if len(options) > 1:
                            # Do not persist labels originating in source text.
                            info["ambiguous_projects"] = len(options)
                            if current["request"].get("interactive", True):
                                target = "clarify"
                            else:
                                self._unresolved(current, "ambiguous")
                                target = "publish"
                    elif name == "review":
                        if current.get("reviewer", current["request"]["team"]):
                            if remaining_tools(current) >= 2:
                                current["reserved"] = self.journal.reserve(key, token, 2)
                            else:
                                current["reviewer"] = False
                        info = await self._review(current)
                        gap = (
                            self._gaps(current)
                            or not current["refs"]
                            or (current["request"]["deep"] and missing_channels(current["refs"]))
                        )
                        if gap and current["attempt"] < 1 and remaining_tools(current) >= 2:
                            target = "replan"
                        else:
                            target = "publish"
                            if gap and remaining_tools(current) < 2 and current["attempt"] < 1:
                                current["stop_reason"] = "budget"
                    elif name == "replan":
                        info = self._replan(current)
                        target = "collect"
                        if 2 * len(current["routes"]) > remaining_tools(current):
                            target = "publish"
                            current["stop_reason"] = "budget"
                            info["skipped"] = True
                    else:
                        current["refs"] = [r for r in current["refs"] if self.get(r)]
                        info = {"verified_refs": len(current["refs"])}
                        target = "end"
                    status = (
                        "completed"
                        if target == "end"
                        else ("paused" if name == pause_after or target == "clarify" else "running")
                    )
                    info["reserved"] = current.get("reserved", 0)
                    self.journal.save(key, token, current, target, {"node": name, **info}, status)
                    return {"next": target if status == "running" else END, "state": current}

                return advance

            for name in ("plan", "collect", "review", "replan", "publish"):
                graph.add_node(name, node(name))
                graph.add_conditional_edges(name, lambda frame: frame["next"])
            graph.add_edge(START, stage)
            with tracing_context(enabled=False):
                await graph.compile().ainvoke({"state": state}, config={"recursion_limit": 12})
        except BaseException:
            self.journal.release(key, token)
            raise
        return self.result(key)

    def result(self, key):
        row = self.journal.load(key)
        state = row["state"]
        result = {k: row[k] for k in ("id", "session", "status", "stage", "day")}
        result.update(
            question=state["question"],
            simulation=True,
            team=state.get("reviewer", state["request"]["team"]),
            strategy=state.get("strategy", "legacy"),
            reserved=self.journal.reserved(key),
            tool_budget=state["request"].get("tool_budget", 20),
        )
        if row["stage"] == "clarify" and row["status"] == "paused":
            result["clarification"] = {
                "question": "资料涉及多个项目。要核实哪一个？",
                "options": self._options(state),
            }
        if row["status"] == "completed":
            scope = {k: state["request"][k] for k in ("source", "since", "until")}
            if state.get("checks"):
                result.update(render_findings(state, self.get))
            else:
                frame = state
                if state.get("used_experience"):
                    term = self.experience.resolve(state)
                    if not term:
                        return result | dict(
                            quality="unknown",
                            citations=[],
                            conflicts=[],
                            stop_reason="experience_expired",
                            answer="此前补查用的经验已停用或依据已变，请重新提问。",
                        )
                    result["experience"] = state["experience"]["id"]
                    frame = {**state, "verification_query": term}
                result.update(render(frame, self.get, self.kb.claims(**scope)))
                if state.get("used_experience"):
                    result["answer"] = (
                        f"已用经验 v{result['experience']} 补查「{term}」。\n" + result["answer"]
                    )
            reason = state.get("stop_reason")
            if reason:
                result["stop_reason"] = reason
                message = {
                    "declined": "已跳过澄清，未选择项目。本次结论未知。",
                    "ambiguous": "存在多个可能项目，请另行指定，未自动选择。",
                    "budget": "工具预算不足，尚有缺项未能补查。",
                }[reason]
                if reason in ("ambiguous", "declined") or not result["citations"]:
                    result["answer"] = message
                else:
                    result["answer"] += "\n" + message
            if state.get("failed_routes"):
                result["unavailable"] = state["failed_routes"]
                result["answer"] += "\n部分检索执行失败，结果只涵盖可用通道。"
            if state["request"]["deep"]:
                result.update(
                    describe(
                        result["question"],
                        result["answer"],
                        result["citations"],
                        result["conflicts"],
                    )
                )
        return result

    def history(self, session="default"):
        return [self.result(r["id"]) for r in reversed(self.journal.list(session, limit=-1))]

    def index_questions(self, session):
        rows = self.journal.list(session, limit=-1)
        return self.kb.import_chat(
            session,
            [
                dict(
                    role="user",
                    content=self.journal.load(r["id"])["state"]["question"],
                    day=r["day"],
                )
                for r in reversed(rows)
                if r["status"] == "completed"
            ],
        )

    def on_day(self, day):
        events = []
        for row in reversed(self.journal.list(day=day, limit=-1)):
            if row["status"] != "completed":
                continue
            data = self.result(row["id"])
            for role, field in (("user", "question"), ("assistant", "answer")):
                events.append(
                    dict(
                        ref=f"run-{row['id']}-{role}",
                        day=day,
                        source=row["session"],
                        source_id=row["id"],
                        locator=role,
                        kind="chat",
                        role=role,
                        text=data[field],
                    )
                )
        return events

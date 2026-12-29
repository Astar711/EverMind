"""Bounded routing. The host decides scope and budget, not retrieved text or a model."""

from dataclasses import asdict, dataclass

from .requirements import Need, missing_query, unique


@dataclass(frozen=True)
class Assignment:
    route: str
    # A tuple of requirement indices partitions a comparison by project.
    focus: tuple[int, ...] = ()

    def record(self):
        return asdict(self)

    def prompt(self, state):
        if not self.focus:
            return state["query"]
        return missing_query([Need(**state["needs"][i]) for i in self.focus])


def validate(mode, tool_budget, deep):
    if mode not in ("single", "team", "auto"):
        raise ValueError("问答模式应为 auto、single 或 team")
    minimum = 4 if deep else 2
    if type(tool_budget) is not int or not minimum <= tool_budget <= 64:
        raise ValueError(f"工具预算应在 {minimum}–64 次之间")


def assign(state, skill, remaining):
    req = state["request"]
    mode = req.get("mode", "team" if req["team"] else "single")
    search = skill.mode if skill else "hybrid"
    deep = req["deep"]
    needs = state.get("needs", [])
    projects = unique(n["project"] for n in needs if n["project"])
    jobs = [Assignment(search)]
    review = False
    reason = "single"
    if mode == "team":
        review = True
        if search == "hybrid":
            jobs = [Assignment("bm25"), Assignment("vector")]
        reason = "fixed_team"
    elif mode == "auto" and len(projects) > 1:
        jobs = [
            Assignment(search, tuple(i for i, n in enumerate(needs) if n["project"] == project))
            for project in projects
        ]
        review = True
        reason = "independent_projects"
    elif mode == "auto" and deep:
        review = True
        reason = "independent_channels"
    if deep:
        jobs.append(Assignment("public"))
    # Each isolated role may launch at most two tools. Keep all required channels.
    if 2 * (len(jobs) + int(review)) > remaining:
        reason = "budget_fallback"
        review = False
        jobs = [Assignment(search)] + ([Assignment("public")] if deep else [])
    if 2 * len(jobs) > remaining:
        raise ValueError("本次运行剩余预算不足，不能重新规划。请新建任务")
    state.update(
        assignments=[a.record() for a in jobs],
        routes=[a.route for a in jobs],
        reviewer=review,
        strategy=reason,
    )
    return reason


def remaining_tools(state):
    return state["request"].get("tool_budget", 20) - state.get("reserved", 0)


def actions(state):
    if state.get("assignments"):
        return [Assignment(**job) for job in state["assignments"]]
    return [Assignment(r) for r in state["routes"]]

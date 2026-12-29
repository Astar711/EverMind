"""A disposable, offline tour used by both CLI users and integration tests."""

import json
from datetime import date, timedelta
from pathlib import Path

from evermind.desk import Desk

QUESTION = "EverMind 首版为何选择 SDK，默认是否重试？"


async def walkthrough(home: Path):
    day = date.today().isoformat()
    notes = home / "notes"
    notes.mkdir()
    (notes / "decision.md").write_text(
        "# 模型适配\n\nEverMind 首版选择官方 SDK，便于观察工具调用、错误和 Token 用量。"
        "\n\n默认创建客户端时设置 max_retries=0，不重试。注入客户端使用它自己的配置。",
        encoding="utf8",
    )
    (notes / "review.txt").write_text(
        "RAG 使用 BM25 和向量检索，再用 RRF 融合排序，回答需带可验证的引用。"
        "\n\nClaim: EverMind | 检索策略 | 混合检索 | 本地版",
        encoding="utf8",
    )
    (notes / "chat.json").write_text(
        json.dumps(
            [
                {"role": "user", "content": "问答怎样防止引用过期？"},
                {"role": "assistant", "content": "更新后核对来源版本。"},
            ]
        ),
        encoding="utf8",
    )
    path = home / "tour.sqlite3"
    events = home / "updates.json"
    events.write_text(
        json.dumps(
            [
                dict(
                    id="news1",
                    title="SDK 重大更新 · 演示",
                    summary="示例项目发布了新的 SDK 接口。",
                    url="https://example.org/news/1",
                )
            ]
        ),
        encoding="utf8",
    )
    with Desk(path) as d:
        docs = d.kb.import_path(notes)
        d.monitor.set_quiet(0, 0)
        d.monitor.subscribe(str(events), "开源项目", keywords="重大更新")
        d.scheduler.schedule("poll", 0)
        d.tick()
        paused = await d.assistant.ask(QUESTION, session="web", pause_after="collect", key="first")
    # Close and reopen the actual database, including the graph checkpoint.
    with Desk(path) as d:
        answer = await d.assistant.resume(paused["id"])
        trace = d.assistant.journal.trace("first")
        roles = [
            agent for entry in trace for agent in entry.get("roles", []) if isinstance(agent, dict)
        ]
        study = await d.assistant.ask("SDK 有哪些更新？", deep=True, session="research")
        unknown = await d.assistant.ask("南极海冰面积", session="empty")
        d.memory.set("role", "Agent 开发工程师")
        d.memory.set("goal", "用真实证据解释工具使用和 RAG")
        exam = d.interviews.start("RAG")
        score = d.interviews.answer(exam["id"], "我会做检索")
        follow = d.interviews.followup(exam["id"])
        retake = d.interviews.start(retake=exam["id"])
        second = d.interviews.answer(
            retake["id"], "使用 BM25 和向量检索，再用 RRF 融合排序，回答附引用。"
        )
        d.projects.create("EverMind", "演示可回查的个人知识库")
        d.projects.add("EverMind", "补充检索失败样本", day)
        d.projects.decide("EverMind", "在每次展示时重新检查引用版本")
        for _ in range(2):
            d.adaptive.feedback("RAG", True)
            d.adaptive.feedback("MCP", False)
        proposal = d.adaptive.propose()
        upgraded = await _upgrade(home, d)
        return dict(
            mode="离线合成演示，临时数据库自动清理",
            sources=len(d.kb.sources()),
            initial_sources=len(docs),
            upgrade=upgraded,
            roles=[r["role"] for r in roles],
            tool_calls=sum(r["trace"]["started"] for r in roles),
            workflow=[r["node"] for r in trace],
            resumed=paused["status"] == "paused" and answer["status"] == "completed",
            answer=answer["answer"]
            .replace(str(notes).lower(), "notes")
            .replace(str(notes), "notes"),
            missing=unknown["answer"],
            research=study["channels"],
            alerts=len(d.monitor.inbox()),
            interview=exam["question"],
            follow_up=follow["question"],
            scores=[score["score"], second["score"]],
            review_events=len(d.review.events(day)),
            project=d.projects.list()[0]["name"],
            strategy=proposal["status"],
        )


async def _upgrade(home: Path, d: Desk):
    """Simulate both the user and the roles exclusively inside the disposable tour."""

    def add(name, text):
        file = home / (name + ".md")
        file.write_text(text, encoding="utf8")
        record = d.kb.import_path(file)[0]
        return d.kb.search("", source=record["source_id"])[0]["ref"]

    for name, body in (
        ("优化目标", "青松项目检索 P95 延迟目标为 45 毫秒。"),
        ("青松压测", "青松项目检索 P95 延迟实测为 63 毫秒。"),
        ("白露压测", "白露项目检索 P95 延迟实测为 72 毫秒。"),
    ):
        add(name, body)

    async def ask(question):
        return await d.assistant.ask(question, session="web", mode="auto")

    partial = await ask("青松项目的 P95 和 P99 延迟实测各是多少？")
    compare = await ask("对比青松项目和白露项目的检索 P95 延迟实测")
    before = await ask("P95 延迟实测是多少？")
    resolved = await d.assistant.resume(before["id"], clarify="青松")
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    d.memory.set("focus", "向量检索", effective=yesterday, reason="演示补录")
    pair = d.memory.compare("focus", yesterday)

    proof = add("索引入门", "分层导航小世界图是一种用于搜索近邻的索引结构。")
    miss = await ask("HNSW")
    fix = await ask("分层导航小世界图")
    xp = d.experience
    skill = xp.propose(miss["id"], fix["id"], proof)
    pos = add("检索复习", "分层导航小世界图通过多个层次寻找邻居。")
    neg = add("基础结构", "倒排表记录某个词出现在哪些文档中。")
    check = xp.evaluate(skill["id"], pos, neg)
    xp.change(skill["id"], "enable", confirmed=True)
    learned = await ask("什么是 HNSW？")

    close = (date.today() + timedelta(days=1)).isoformat()
    jobs = home / "career.json"
    jobs.write_text(
        json.dumps(
            [
                dict(id="opening", title="Agent 开发实习 · 示例", summary="报名截止 " + close),
                dict(id="brief", title="Agent 团队分享 · 示例", summary="日常岗位介绍"),
                dict(id="general", title="通用活动安排 · 示例", summary="会议室调整"),
            ]
        ),
        encoding="utf8",
    )
    source = d.monitor.subscribe(str(jobs), "岗位", keywords="Agent")
    d.monitor.poll(source)
    choices = d.monitor.attention.sample()

    # Leave an actual waiting task so the browser tour can exercise resumption.
    pending = await ask("检索 P95 延迟实测值是多少？")
    return dict(
        missing_items=[r["label"] for r in partial["findings"] if r["status"] == "unknown"],
        comparison=dict(
            strategy=compare["strategy"],
            reserved=compare["reserved"],
            quotes=[c["quote"] for c in compare["citations"]],
        ),
        clarified=dict(
            choices=before["clarification"]["options"], quote=resolved["citations"][0]["quote"]
        ),
        pending=pending["stage"],
        memory=dict(valid_on=yesterday, then=pair["then"], today=pair["revised"]["value"]),
        experience=dict(
            before=miss["quality"],
            scores=check["scores"],
            after=learned["quality"],
            version=learned["experience"],
        ),
        reminders=dict(
            mode=d.monitor.attention.stats()["mode"], actions=[c["advice"] for c in choices]
        ),
    )

"""跨进程可继续的显式记忆、任务和决策。"""

from contextlib import closing

import pytest

from evermind.applications.project_management import Projects
from evermind.memory import Memory
from evermind.storage import connect


def test_memory_history_is_append_only_and_restores_after_restart(tmp_path):
    path = tmp_path / "private.sqlite"
    with closing(connect(path)) as db:
        memory = Memory(db)
        assert memory.get("role", "工程师") == "工程师"
        memory.set("role", "前端开发")
        memory.set("role", "Agent 开发")
        memory.set("goal", "练习知识检索")
        assert memory.rollback("role", 1)["version"] == 3
    with closing(connect(path)) as db:
        memory = Memory(db)
        assert memory.get("role") == "前端开发"
        assert [r["version"] for r in memory.history("role")] == [1, 2, 3]
        assert memory.history("role")[1]["value"] == "Agent 开发"
        memory.rollback("role", 0)
        assert memory.get("role", "测试") == "测试"
        assert [r["key"] for r in memory.current()] == ["goal"]
        with pytest.raises(ValueError):
            memory.rollback("role", 78)
        with pytest.raises(ValueError):
            memory.set("detail", "命令")
        with pytest.raises(ValueError):
            memory.set("role", " ")


def test_projects_resume_goals_decisions_and_blockers(tmp_path):
    path = tmp_path / "projects.sqlite"
    with closing(connect(path)) as db:
        p = Projects(db)
        p.create("Agent", "练习检索")
        p.create("企业项目", "复习")
        p.revise("Agent", "检索与复核")
        p.decide("Agent", "先对照本地词法检索")
        task = p.add("Agent", "整理数据")
        second = p.add("Agent", "复盘", "2026-12-21")
        with pytest.raises(ValueError):
            p.update(task["id"], "blocked")
        p.update(task["id"], "blocked", "缺少授权")
        assert len(p.reminders("2026-12-20")) == 1
        assert len(p.reminders("2026-12-21")) == 2
    with closing(connect(path)) as db:
        p = Projects(db)
        project = p.show("Agent")
        assert project["goal"] == "检索与复核"
        assert project["tasks"][0]["note"] == "缺少授权"
        assert project["decisions"][0]["content"] == "先对照本地词法检索"
        assert p.show("企业项目")["tasks"] == []
        assert p.list()[0]["blocked"] == 1
        p.update(task["id"], "doing")
        p.update(second["id"], "done")
        assert p.reminders("2026-12-22") == []
        assert p.list()[0]["done"] == 1
        assert [e["content"] for e in p.show("Agent")["history"] if e["event"] == "blocked"] == [
            "缺少授权"
        ]
        with pytest.raises(ValueError):
            p.create("Agent", "重复")
        with pytest.raises(ValueError):
            p.add("Agent", "无效日期", "2026-02-30")
        with pytest.raises(ValueError):
            p.add("未建立项目", "任务")
        with pytest.raises(ValueError):
            p.update(task["id"], "unknown")
        with pytest.raises(ValueError):
            p.update(999, "doing")

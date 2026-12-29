"""固定时钟演练步骤恢复、租约接管、日历跨越和本地收件箱。"""

import json
from datetime import datetime, timedelta

import pytest

from evermind.applications.daily_research import Monitor
from evermind.runtime import LeaseLost, Scheduler
from evermind.storage import connect

T = datetime(2026, 12, 29, 12)


@pytest.fixture
def connections(tmp_path):
    path = tmp_path / "runtime.db"
    first = connect(path)
    second = connect(path)
    try:
        yield first, second
    finally:
        first.close()
        second.close()


def test_recurring_job_checkpoint_retry_after_restart(connections):
    first, second = connections
    scheduler = Scheduler(first)
    key = scheduler.schedule("watch", 15, {"n": 1}, start_at=T)
    assert scheduler.schedule("watch", 15, {"n": 1}, start_at=T) == key
    effects = []

    def handler(job):
        assert job.payload == {"n": 1}
        total = job.step("read", lambda: effects.append(job.run_id) or {"n": 42})
        assert total["n"] == 42
        raise ValueError("should not reach logs")

    assert scheduler.run_due({"watch": handler}, now=T - timedelta(minutes=1)) == []
    failed = scheduler.run_due({"watch": handler}, now=T)
    assert failed[0]["status"] == "retry"
    assert "should not" not in str(failed) + str(scheduler.jobs())
    assert scheduler.run_due({"watch": handler}, now=T) == []
    new = Scheduler(second)
    results = new.run_due(
        {"watch": lambda job: job.step("read", lambda: pytest.fail())},
        now=T + timedelta(seconds=15),
    )
    assert results[0]["result"] == {"n": 42}
    assert effects == [failed[0]["run_id"]] == [results[0]["run_id"]]
    assert new.jobs()[0]["status"] == "scheduled"
    assert first.execute("SELECT count(*) FROM runtime_steps").fetchone()[0] == 0
    tomorrow = T + timedelta(days=1)
    following = new.run_due({"watch": lambda job: job.step("read", lambda: 10)}, now=tomorrow)
    assert following[0]["run_id"] != effects[0] and following[0]["result"] == 10
    assert new.run_due({"watch": handler}, now=tomorrow) == []
    assert new.cancel(key) and not new.cancel(key)
    assert new.run_due({"watch": handler}, now=tomorrow + timedelta(days=1)) == []


def test_expired_lease_excludes_old_worker(connections):
    first, second = connections
    a = Scheduler(first, lease_seconds=10)
    b = Scheduler(second, lease_seconds=10)
    a.schedule("publish", 0, start_at=T)

    def slow(job):
        assert job.step("collect", lambda: "stable") == "stable"
        assert b.run_due({"publish": lambda _: pytest.fail()}, now=T + timedelta(seconds=5)) == []
        recovered = b.run_due(
            {"publish": lambda j: j.step("collect", lambda: pytest.fail())},
            now=T + timedelta(seconds=11),
        )
        assert recovered[0]["result"] == "stable"
        assert recovered[0]["run_id"] == job.run_id
        with pytest.raises(LeaseLost):
            job.step("stale", lambda: pytest.fail())
        return "discard"

    result = a.run_due({"publish": slow}, now=T)[0]
    assert result["status"] == "lost" and result["result"] is None
    assert b.jobs()[0]["status"] == "completed"


def test_lease_recovery_after_interruption(connections):
    first, second = connections
    a = Scheduler(first, lease_seconds=10)
    b = Scheduler(second, lease_seconds=10)
    a.schedule("report", 0, start_at=T)

    def die(job):
        job.step("saved", lambda: 33)
        raise SystemExit

    with pytest.raises(SystemExit):
        a.run_due({"report": die}, now=T)
    assert not b.run_due({"report": die}, now=T)
    resumed = b.run_due(
        {"report": lambda j: j.step("saved", lambda: pytest.fail())}, now=T + timedelta(seconds=30)
    )
    assert resumed[0]["result"] == 33


def test_backoff_resume_and_explicit_key_conflict(connections):
    first, _ = connections
    scheduler = Scheduler(first, max_attempts=1)
    job_id = scheduler.schedule("a", 0, start_at=T, key="once")
    with pytest.raises(ValueError):
        scheduler.schedule("a", 0, start_at=T, key="once", payload={"new": True})
    failed = scheduler.run_due({}, now=T)[0]
    assert failed["status"] == "failed" and failed["error"] == "unregistered_job"
    assert scheduler.run_due({}, now=T + timedelta(days=1)) == []
    assert scheduler.resume(job_id, now=T)
    assert scheduler.run_due({"a": lambda job: job.run_id}, now=T)[0]["result"] == failed["run_id"]
    assert not scheduler.resume(job_id, now=T)


def test_monitor_and_poll_after_crash_between_store_and_checkpoint(connections, tmp_path):
    """模拟业务已提交、步骤尚未记账时崩溃，重做 poll 不会形成重复提醒。"""
    first, second = connections
    monitor = Monitor(first)
    monitor.set_quiet(0, 0)
    path = tmp_path / "public.json"
    path.write_text(json.dumps([{"title": "Agent new job"}]))
    monitor.subscribe(str(path), "job", keywords="agent")
    a = Scheduler(first)
    a.schedule("poll", 60, start_at=T)

    def action():
        monitor.poll(now=T)
        raise RuntimeError

    item = a.run_due({"poll": lambda job: job.step("poll", action)}, now=T)[0]
    assert item["status"] == "retry"
    b = Scheduler(second)
    feed = Monitor(second)
    result = b.run_due(
        {"poll": lambda job: job.step("poll", lambda: feed.poll(now=T))},
        now=T + timedelta(minutes=1),
    )[0]
    assert result["status"] == "completed" and result["result"][0]["alerts"] == 0
    assert len(feed.inbox(now=T)) == 1

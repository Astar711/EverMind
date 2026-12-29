import time
from datetime import datetime
from pathlib import Path

import typer

from .common import confirm, desk, emit


def register(app):
    feed = typer.Typer(help="技术、论文、开源项目和岗位的明确订阅", no_args_is_help=True)
    app.add_typer(feed, name="feed")

    @feed.command("add")
    def subscribe(
        ctx: typer.Context,
        source: str,
        category: str,
        keywords: str = "",
        minutes: int = 60,
        yes: bool = False,
    ):
        """订阅公开 HTTPS 或本地 RSS、Atom、JSON。关键词用逗号分隔。"""
        confirm(yes, f"允许定期读取 {source.split('?', 1)[0]} 并保存在本机？")
        sid = desk(ctx).monitor.subscribe(
            source, category, keywords=keywords, interval_minutes=minutes
        )
        emit(ctx, {"source_id": sid})

    @feed.command("list")
    def subscriptions(ctx: typer.Context):
        """查看来源及上次检查的状态。"""
        emit(ctx, desk(ctx).monitor.subscriptions())

    @feed.command("remove")
    def remove(ctx: typer.Context, source_id: str, yes: bool = False):
        """取消订阅，同时移除该来源的条目。"""
        confirm(yes, "确认移除该订阅和关联数据？")
        emit(ctx, {"removed": desk(ctx).monitor.unsubscribe(source_id)})

    @feed.command()
    def poll(ctx: typer.Context, source_id: str | None = None, due_only: bool = False):
        """检查全部或指定已授权订阅。"""
        emit(ctx, desk(ctx).monitor.poll(source_id, due_only=due_only))

    @feed.command()
    def report(
        ctx: typer.Context, day: str | None = typer.Argument(None), include_quiet: bool = False
    ):
        """生成有来源的每日调研报告。"""
        emit(ctx, desk(ctx).monitor.report(day, include_quiet=include_quiet))

    @feed.command("audit")
    def audit(ctx: typer.Context, limit: int = 9):
        """分层抽查及时提醒、日报与静默三类决策，不改变已读状态。"""
        policy = desk(ctx).monitor.attention
        emit(ctx, dict(stats=policy.stats(), samples=policy.sample(limit)))

    @feed.command("label")
    def label(ctx: typer.Context, id: int, expected: str):
        """记录期待的处理方式 now、digest、quiet。clear 清除标注。"""
        emit(ctx, desk(ctx).monitor.attention.label(id, expected))

    @feed.command("policy")
    def policy(ctx: typer.Context, mode: str = typer.Argument(""), yes: bool = False):
        """不传模式查看统计。shadow 只对照，apply 明确启用通过抽查的策略。"""
        engine = desk(ctx).monitor.attention
        if not mode:
            return emit(ctx, engine.stats())
        confirm(yes, f"确认将后续本地订阅策略改为 {mode}？已投递的提醒保持原状。")
        emit(ctx, engine.configure(mode, confirmed=True))

    @feed.command()
    def quiet(ctx: typer.Context, start: int, end: int):
        """设置本机静默时段，起止小时相同表示关闭。"""
        desk(ctx).monitor.set_quiet(start, end)
        emit(ctx, {"start": start, "end": end})

    @app.command()
    def inbox(ctx: typer.Context, unread: bool = False, read: str = ""):
        """查询本地重要提醒，--read 指定一条已读。"""
        mon = desk(ctx).monitor
        emit(ctx, {"read": mon.mark_read(read)} if read else mon.inbox(unread_only=unread))

    jobs = typer.Typer(help="本地计划任务与失败恢复", no_args_is_help=True)
    app.add_typer(jobs, name="jobs")

    @jobs.command("add")
    def schedule(
        ctx: typer.Context,
        name: str,
        minutes: int,
        question: str = "",
        directory: Path | None = None,
        at: str = "",
        key: str | None = None,
        yes: bool = False,
    ):
        """周期分钟数，0 为一次。任务名 poll、review、research、scan，--at 本地 ISO 时间。"""
        payload = {}
        if name == "research" and question.strip():
            payload = {"question": question}
        elif name == "scan" and directory and directory.is_dir() and not directory.is_symlink():
            confirm(yes, f"允许定期索引 {directory.resolve()} 下的资料？")
            payload = {"directory": str(directory.resolve())}
        elif name not in ("poll", "review"):
            raise ValueError("使用 poll、review、research --question 或 scan --directory")
        stamp = datetime.fromisoformat(at) if at else None
        jid = desk(ctx).scheduler.schedule(name, minutes, payload, key=key, start_at=stamp)
        emit(ctx, {"job_id": jid})

    @jobs.command("list")
    def list_jobs(ctx: typer.Context):
        """检查到期时间和调度状态。"""
        emit(ctx, desk(ctx).scheduler.jobs())

    @jobs.command("cancel")
    def stop(ctx: typer.Context, job_id: str):
        """终止后续调度。"""
        emit(ctx, {"cancelled": desk(ctx).scheduler.cancel(job_id)})

    @jobs.command("resume")
    def retry(ctx: typer.Context, job_id: str):
        """恢复失败的运行。"""
        emit(ctx, {"resumed": desk(ctx).scheduler.resume(job_id)})

    @app.command()
    def tick(ctx: typer.Context):
        """执行一批到期作业，可交给系统计划任务定期运行。"""
        emit(ctx, desk(ctx).tick())

    @app.command()
    def watch(ctx: typer.Context, seconds: int = 30, once: bool = False):
        """前台检查到期订阅和定时作业，显示本地新提醒，Ctrl+C 停止。"""
        if not 1 <= seconds <= 86400:
            raise ValueError("间隔应在 1 到 86400 秒之间")
        d = desk(ctx)
        seen = set()
        while True:
            feeds = d.monitor.poll(due_only=True)
            jobs = d.tick()
            items = d.monitor.inbox(unread_only=True)
            fresh = [a for a in items if a["alert_id"] not in seen]
            seen = {a["alert_id"] for a in items}
            if feeds or jobs or fresh or once:
                emit(ctx, {"alerts": fresh, "feeds": feeds, "jobs": jobs})
            if once:
                return
            time.sleep(seconds)

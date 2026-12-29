import asyncio
from pathlib import Path

import typer

from .common import confirm, desk, emit


def register(app):
    library = typer.Typer(help="导入、检查和撤销本地索引", no_args_is_help=True)
    app.add_typer(library, name="library")
    sessions = typer.Typer(help="查阅、收录或清理会话", no_args_is_help=True)
    app.add_typer(sessions, name="session")

    @library.command("add")
    def add(
        ctx: typer.Context,
        path: Path,
        day: str | None = None,
        sync: bool = False,
        yes: bool = typer.Option(False, "--yes", "-y"),
    ):
        """本地导入笔记、PDF 或聊天导出。--sync 同步移除本目录已消失的索引。"""
        if path.is_dir():
            confirm(
                yes,
                f"允许递归索引 {path} 中支持的文件"
                + (" 并清理已消失的索引" if sync else "")
                + "？",
            )
        emit(ctx, desk(ctx).kb.import_path(path, day=day, sync=sync))

    @library.command("git")
    def git_import(ctx: typer.Context, repo: Path, limit: int = 100, yes: bool = False):
        """读取指定本地仓库的提交记录。"""
        confirm(yes, f"允许收录 {repo} 的提交记录？")
        emit(ctx, desk(ctx).kb.import_git(repo, limit=limit))

    @library.command("list")
    def sources(ctx: typer.Context):
        """列出来源编号、当前版本与片段数。"""
        emit(ctx, desk(ctx).kb.sources())

    @library.command("history")
    def changes(ctx: typer.Context, source_id: str):
        """查看来源版本和知识变化。"""
        emit(ctx, desk(ctx).kb.history(source_id))

    @library.command("remove")
    def remove(ctx: typer.Context, source_id: str, yes: bool = False):
        """移除来源和派生索引，保留原文件。"""
        confirm(yes, f"移除 {source_id} 的索引和关联练习？")
        emit(ctx, {"removed": desk(ctx).kb.remove(source_id)})

    @app.command()
    def search(
        ctx: typer.Context,
        query: str,
        mode: str = "hybrid",
        limit: int = 6,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ):
        """本地检索。可选 hybrid、bm25、vector。"""
        emit(
            ctx,
            desk(ctx).kb.search(
                query, mode=mode, limit=limit, source=source, since=since, until=until
            ),
        )

    @app.command()
    def cite(ctx: typer.Context, ref: str):
        """根据引用编号回查原文版本。"""
        row = desk(ctx).assistant.get(ref)
        if not row:
            raise ValueError("引用已失效或不存在")
        emit(ctx, row)

    @app.command()
    def wiki(ctx: typer.Context, topic: str = ""):
        """展示由当前来源生成的 Markdown Wiki。"""
        emit(ctx, desk(ctx).kb.wiki(topic))

    @app.command()
    def claims(ctx: typer.Context):
        """查看结构化主张及冲突。"""
        emit(ctx, desk(ctx).kb.claims())

    @app.command()
    def graph(ctx: typer.Context):
        """显示知识图谱的节点和边。"""
        emit(ctx, desk(ctx).kb.graph())

    @app.command()
    def ask(
        ctx: typer.Context,
        question: str,
        session: str = "default",
        single: bool = False,
        mode: str = "auto",
        tool_budget: int = 20,
        source: str | None = None,
        since: str | None = None,
        until: str | None = None,
        skill: str = "",
        pause_after: str = "",
        key: str | None = None,
    ):
        """本地查证。--mode auto 按需分工，team 固定组队，single 单路检索。"""
        emit(
            ctx,
            asyncio.run(
                desk(ctx).assistant.ask(
                    question,
                    session=session,
                    mode="single" if single else mode,
                    tool_budget=tool_budget,
                    source=source,
                    since=since,
                    until=until,
                    skill=skill,
                    pause_after=pause_after,
                    key=key,
                )
            ),
        )

    @app.command()
    def research(
        ctx: typer.Context,
        question: str,
        session: str = "research",
        pause_after: str = "",
        mode: str = "auto",
        tool_budget: int = 20,
    ):
        """联合已入库的公开和本地依据进行多角色查证，不发起网络请求。"""
        emit(
            ctx,
            asyncio.run(
                desk(ctx).assistant.ask(
                    question,
                    session=session,
                    deep=True,
                    mode=mode,
                    tool_budget=tool_budget,
                    pause_after=pause_after,
                )
            ),
        )

    @app.command()
    def runs(ctx: typer.Context, session: str | None = None):
        """列出已完成及可恢复的任务。"""
        emit(ctx, desk(ctx).assistant.journal.list(session))

    @app.command()
    def resume(
        ctx: typer.Context,
        run_id: str,
        steer: str = "",
        pause_after: str = "",
        clarify: str = "",
        decline: bool = False,
    ):
        """恢复。--clarify 选择项目，--decline 跳过澄清，--steer 换问题。"""
        emit(
            ctx,
            asyncio.run(
                desk(ctx).assistant.resume(
                    run_id, steer=steer, pause_after=pause_after, clarify=clarify, decline=decline
                )
            ),
        )

    @app.command()
    def cancel(ctx: typer.Context, run_id: str):
        """取消任务，拒绝旧执行者的后续提交。"""
        emit(ctx, {"cancelled": desk(ctx).assistant.journal.cancel(run_id)})

    @app.command()
    def trace(ctx: typer.Context, run_id: str):
        """展示分工、检索、复核和执行轨迹。"""
        emit(ctx, desk(ctx).assistant.journal.trace(run_id))

    @sessions.command("show")
    def history(ctx: typer.Context, name: str = "default"):
        """查看指定会话中保留的运行记录。"""
        emit(ctx, desk(ctx).assistant.history(name))

    @sessions.command("index")
    def collect(ctx: typer.Context, name: str, yes: bool = False):
        """显式收录本地会话中的提问，防止将派生回答反复作为证据。"""
        confirm(yes, "收录会话中的用户提问为独立知识来源？")
        emit(ctx, desk(ctx).assistant.index_questions(name))

    @sessions.command("forget")
    def forget(ctx: typer.Context, name: str, yes: bool = False):
        """删除该会话和轨迹。另行收录的来源需用 library remove 撤销。"""
        confirm(yes, "删除本地会话和轨迹？")
        emit(ctx, {"removed": desk(ctx).assistant.journal.forget(name)})

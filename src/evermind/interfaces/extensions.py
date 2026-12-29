import os
from pathlib import Path
from typing import Annotated

import typer

from .common import confirm, desk, emit


def register(app):
    skill = typer.Typer(help="声明式技能管理，无动态脚本权限", no_args_is_help=True)
    app.add_typer(skill, name="skill")

    @skill.command("install")
    def install(ctx: typer.Context, path: Path):
        """载入或更新 JSON 清单，安装后默认停用。"""
        emit(ctx, desk(ctx).skills.install(path))

    @skill.command("list")
    def list_skills(ctx: typer.Context):
        """查看清单及启用状态。"""
        emit(ctx, desk(ctx).skills.list())

    @skill.command("change")
    def change(ctx: typer.Context, name: str, action: str):
        """enable、disable 或 remove。"""
        emit(ctx, desk(ctx).skills.change(name, action))

    experience = typer.Typer(help="从一次纠正中提炼需要验证的本地检索经验", no_args_is_help=True)
    app.add_typer(experience, name="experience")

    @experience.command()
    def propose(ctx: typer.Context, miss: str, fix: str, proof: str):
        """依次提供缺证运行、纠正运行和已核对的引用编号。"""
        emit(ctx, desk(ctx).experience.propose(miss, fix, proof))

    @experience.command()
    def evaluate(ctx: typer.Context, version: int, positive: str, negative: str):
        """选择独立资料中的正例与反例引用，比较有无经验的检索结果。"""
        emit(ctx, desk(ctx).experience.evaluate(version, positive, negative))

    @experience.command("list")
    def show_experience(ctx: typer.Context):
        """查看本地候选、独立评测和启用状态。"""
        emit(ctx, desk(ctx).experience.list())

    @experience.command("history")
    def experience_events(ctx: typer.Context):
        """查看提炼、验证、批准与回滚记录。"""
        emit(ctx, desk(ctx).experience.history())

    @experience.command("change")
    def change_experience(ctx: typer.Context, version: int, action: str, yes: bool = False):
        """enable 启用，disable 停用，rollback 回到上一已验证版本，remove 移除。"""
        store = desk(ctx).experience
        row = store.show(version)
        confirm(yes, f"确认对经验 v{version} {row['topic']} → {row['target']} 执行 {action}？")
        emit(ctx, store.change(version, action, confirmed=True))

    @app.command("mcp")
    def mcp_server(ctx: typer.Context, source_id: str, yes: bool = False):
        """为可信本地客户端启动只读 stdio MCP，限指定来源的当前版本。"""
        from .mcp import build_server

        if not yes:
            raise ValueError("stdio 可能向调用方提供资料。审核来源和调用方后请显式使用 --yes")
        build_server(ctx.find_root().obj["path"], source_id).run(transport="stdio")

    @app.command()
    def sandbox(
        ctx: typer.Context,
        path: Path,
        args: Annotated[list[int] | None, typer.Argument()] = None,
        function: str = "run",
        remote: bool = False,
        yes: bool = False,
    ):
        """执行无系统权限的 WAT 整数函数。远程执行需要显式指定 --remote --yes。"""
        from evermind.sandbox import run_local, run_remote

        if (
            path.suffix.lower() != ".wat"
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > 8192
        ):
            raise ValueError("仅接受本地 8 KiB 以内的 WAT 文件")
        program = path.read_text(encoding="utf-8")
        if remote:
            if not yes:
                raise ValueError("远程执行会发送该程序与整数参数，确认后须显式使用 --yes")
            value = run_remote(
                program,
                args or [],
                function=function,
                approved=True,
                endpoint=os.environ.get("EVERMIND_WORKER_ENDPOINT", ""),
                token=os.environ.get("EVERMIND_WORKER_TOKEN", ""),
            )
        else:
            value = run_local(program, args or [], function=function)
        emit(ctx, value)

    @app.command()
    def serve(ctx: typer.Context, port: int = 8765, watch: bool = False):
        """启动本机界面。--watch 同时检查已批准的到期订阅和计划任务。"""
        from .web import serve as start

        if not 1024 <= port <= 65535:
            raise ValueError("请选择 1024 至 65535 的端口")
        start(ctx.find_root().obj["path"], port, watch=watch)

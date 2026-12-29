"""EverMind local assistant. Opening help never imports private files."""

from pathlib import Path
from typing import Annotated

import typer

from evermind import __version__
from evermind.interfaces import extensions, knowledge_cli, learn_cli, monitor_cli
from evermind.interfaces.common import LocalGroup

app = typer.Typer(
    cls=LocalGroup,
    name="evermind",
    help="EverMind — 面向知识工作者的持续学习型个人智能体。",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"evermind {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    ctx: typer.Context,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="显示版本号并退出。",
        ),
    ] = False,
    db: Annotated[Path, typer.Option("--db", envvar="EVERMIND_DB", help="本地数据库路径")] = Path(
        "workspace/evermind.sqlite3"
    ),
    as_json: bool = typer.Option(False, "--json", help="以结构化 JSON 输出"),
) -> None:
    """EverMind · 本地知识、学习与主动提醒。问答使用离线模拟角色。"""
    ctx.obj = {"path": db, "json": as_json}


knowledge_cli.register(app)
learn_cli.register(app)
monitor_cli.register(app)
extensions.register(app)


@app.command()
def demo(ctx: typer.Context, web: bool = False, port: int = 8765):
    """用独立临时数据库离线体验全流程，--web 保留至界面关闭。"""
    import asyncio
    from tempfile import TemporaryDirectory

    from evermind.interfaces.common import emit
    from evermind.interfaces.demo import walkthrough

    with TemporaryDirectory(prefix="evermind-") as folder:
        path = Path(folder)
        emit(ctx, asyncio.run(walkthrough(path)))
        if web:
            from evermind.interfaces.web import serve

            if not 1024 <= port <= 65535:
                raise ValueError("请选择 1024 至 65535 的端口")
            serve(path / "tour.sqlite3", port)


def main() -> None:
    """控制台脚本入口（`evermind` 命令）。"""
    app()


if __name__ == "__main__":
    main()

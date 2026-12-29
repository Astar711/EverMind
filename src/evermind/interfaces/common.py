"""One local database per CLI invocation, deterministic JSON for automation."""

import json
import re
import sqlite3

import typer
from typer.core import TyperGroup

from evermind.desk import Desk


class LocalGroup(TyperGroup):
    def invoke(self, ctx):
        try:
            return super().invoke(ctx)
        except (ValueError, FileNotFoundError, PermissionError) as exc:
            typer.echo(clean(str(exc)), err=True)
            raise typer.Exit(1) from None
        except (sqlite3.Error, OSError) as exc:
            typer.echo(f"本地操作失败，请核对输入及路径权限（{type(exc).__name__}）", err=True)
            raise typer.Exit(1) from None


def desk(ctx: typer.Context) -> Desk:
    root = ctx.find_root()
    if "desk" not in root.obj:
        root.obj["desk"] = root.with_resource(Desk(root.obj["path"]))
    return root.obj["desk"]


def clean(text):
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", "", text)


def emit(ctx: typer.Context, value) -> None:
    if ctx.find_root().obj["json"]:
        typer.echo(json.dumps(value, ensure_ascii=False, default=str))
    elif isinstance(value, str):
        typer.echo(clean(value))
    elif isinstance(value, dict) and "simulation" in value:
        typer.echo(clean(f"{value['id']}  {value['status']}  · 本地模拟"))
        if "answer" in value:
            typer.echo(clean(value["answer"]))
        elif "clarification" in value:
            item = value["clarification"]
            typer.echo(clean(item["question"] + "  " + " / ".join(item["options"])))
            typer.echo(f"选择项目 evermind resume {value['id']} --clarify 项目名")
            typer.echo(f"跳过澄清 evermind resume {value['id']} --decline")
        elif value["status"] == "paused":
            typer.echo(f"继续执行 evermind resume {value['id']}")
    else:
        typer.echo(clean(json.dumps(value, ensure_ascii=False, indent=2, default=str)))


def confirm(yes: bool, message: str):
    if not yes:
        typer.confirm(clean(message), abort=True, default=False)

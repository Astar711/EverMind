"""Declarative search policies. No modules, shell commands or credentials in a skill."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Skill(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,39}$")
    description: str = Field(min_length=1, max_length=160)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    limit: int = Field(default=5, ge=1, le=8)
    detail: Literal["brief", "normal", "full"] = "normal"


class Skills:
    def __init__(self, db):
        self.db = db
        db.execute(
            "CREATE TABLE IF NOT EXISTS skills(name TEXT PRIMARY KEY,"
            "manifest TEXT NOT NULL, enabled INTEGER NOT NULL)"
        )

    def install(self, path: Path):
        if (
            path.is_symlink()
            or path.suffix.lower() != ".json"
            or not path.is_file()
            or path.stat().st_size > 8192
        ):
            raise ValueError("只接受 8 KiB 以内的本地 JSON 技能")
        try:
            skill = Skill.model_validate_json(path.read_bytes())
        except ValueError as exc:
            raise ValueError("技能清单无效，仅支持名称、描述、检索方式、条数和详略") from exc
        with self.db:
            self.db.execute(
                "INSERT INTO skills VALUES(?,?,0) ON CONFLICT(name) "
                "DO UPDATE SET manifest=excluded.manifest,enabled=0",
                (skill.name, skill.model_dump_json()),
            )
        return skill.model_dump() | {"enabled": False}

    def list(self):
        return [
            json.loads(r["manifest"]) | {"enabled": bool(r["enabled"])}
            for r in self.db.execute("SELECT * FROM skills ORDER BY name")
        ]

    def change(self, name, action):
        if action not in ("enable", "disable", "remove"):
            raise ValueError("技能操作须为 enable / disable / remove")
        with self.db:
            cur = (
                self.db.execute("DELETE FROM skills WHERE name=?", (name,))
                if action == "remove"
                else self.db.execute(
                    "UPDATE skills SET enabled=? WHERE name=?", (int(action == "enable"), name)
                )
            )
            if not cur.rowcount:
                raise ValueError("没有该技能")
        return {"name": name, "action": action}

    def load(self, name):
        row = self.db.execute(
            "SELECT manifest FROM skills WHERE name=? AND enabled=1", (name,)
        ).fetchone()
        if not row:
            raise ValueError("技能不存在或尚未启用")
        return Skill.model_validate_json(row["manifest"])

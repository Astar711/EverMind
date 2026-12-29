"""按项目恢复学习目标、任务、决定和阻塞。提醒只在本地按日查询。"""

from __future__ import annotations

from sqlite3 import Connection, IntegrityError

from evermind.memory.fields import calendar_day
from evermind.memory.fields import text as required


class Projects:
    def __init__(self, db: Connection):
        self.db = db
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_projects (
                name TEXT PRIMARY KEY, goal TEXT NOT NULL
            )""")
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project TEXT NOT NULL REFERENCES learn_projects(name),
                title TEXT NOT NULL, due TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'todo', note TEXT NOT NULL DEFAULT ''
            )""")
        db.execute("""
            CREATE TABLE IF NOT EXISTS learn_project_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project TEXT NOT NULL REFERENCES learn_projects(name),
                task_id INTEGER REFERENCES learn_tasks(id), event TEXT NOT NULL,
                content TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)

    def _log(self, name: str, event: str, content: str, task_id: int | None = None) -> dict:
        return dict(
            self.db.execute(
                """INSERT INTO learn_project_log(project,task_id,event,content)
               VALUES (?,?,?,?) RETURNING *""",
                (name, task_id, event, content),
            ).fetchone()
        )

    def _project(self, name: str) -> dict:
        row = self.db.execute(
            "SELECT * FROM learn_projects WHERE name=?", (required(name, 120),)
        ).fetchone()
        if not row:
            raise ValueError("找不到该项目")
        return dict(row)

    def create(self, name: str, goal: str) -> dict:
        name, goal = required(name, 120), required(goal)
        try:
            with self.db:
                self.db.execute("INSERT INTO learn_projects VALUES(?,?)", (name, goal))
                self._log(name, "created", goal)
        except IntegrityError as exc:
            raise ValueError("项目已存在") from exc
        return self._project(name)

    def revise(self, project: str, goal: str) -> dict:
        name, goal = self._project(project)["name"], required(goal)
        with self.db:
            self.db.execute("UPDATE learn_projects SET goal=? WHERE name=?", (goal, name))
            self._log(name, "goal", goal)
        return self._project(name)

    def add(self, project: str, title: str, due: str = "") -> dict:
        name, title = self._project(project)["name"], required(title)
        if due:
            due = calendar_day(due)
        with self.db:
            task = self.db.execute(
                """INSERT INTO learn_tasks(project,title,due)
                   VALUES(?,?,?) RETURNING *""",
                (name, title, due),
            ).fetchone()
            self._log(name, "todo", title, task["id"])
        return dict(task)

    def update(self, task_id: int, status: str, note: str = "") -> dict:
        if status not in {"todo", "doing", "blocked", "done"}:
            raise ValueError("任务状态应为 todo、doing、blocked 或 done")
        if status == "blocked" and not note.strip():
            raise ValueError("阻塞时请记录原因")
        note = required(note) if note else ""
        with self.db:
            task = self.db.execute(
                "UPDATE learn_tasks SET status=?,note=? WHERE id=? RETURNING *",
                (status, note, task_id),
            ).fetchone()
            if not task:
                raise ValueError("找不到该任务")
            self._log(task["project"], status, note, task_id)
        return dict(task)

    def decide(self, project: str, text: str) -> dict:
        name = self._project(project)["name"]
        with self.db:
            return self._log(name, "decision", required(text))

    def show(self, project: str) -> dict:
        result = self._project(project)
        key = (result["name"],)
        result["tasks"] = [
            dict(r)
            for r in self.db.execute("SELECT * FROM learn_tasks WHERE project=? ORDER BY id", key)
        ]
        result["history"] = [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM learn_project_log WHERE project=? ORDER BY id", key
            )
        ]
        result["decisions"] = [r for r in result["history"] if r["event"] == "decision"]
        return result

    def context(self, project: str) -> dict | None:
        """仅取该项目目标和一项未解除阻塞的任务标题，避免将私有说明写入题面。"""
        row = self.db.execute(
            """SELECT p.goal,t.id,t.title FROM learn_projects p
               LEFT JOIN learn_tasks t ON t.project=p.name AND t.status='blocked'
               WHERE p.name=? ORDER BY t.id DESC LIMIT 1""",
            (required(project, 120),),
        ).fetchone()
        return dict(row) if row else None

    def list(self) -> list[dict]:
        return [
            dict(row)
            for row in self.db.execute("""
            SELECT p.name, p.goal, COUNT(t.id) AS total,
                   COUNT(*) FILTER (WHERE t.status='blocked') AS blocked,
                   COUNT(*) FILTER (WHERE t.status='done') AS done
            FROM learn_projects p LEFT JOIN learn_tasks t ON p.name=t.project
            GROUP BY p.name, p.goal ORDER BY p.name
        """)
        ]

    def reminders(self, day: str) -> list[dict]:
        rows = self.db.execute(
            """
            SELECT * FROM learn_tasks WHERE status!='done' AND
            (status='blocked' OR (due!='' AND due<=?))
            ORDER BY status='blocked' DESC, due, id
        """,
            (calendar_day(day),),
        )
        return [dict(row) for row in rows]

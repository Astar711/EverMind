"""Composition root: opening a desk never starts an agent, scheduler or network connection."""

import asyncio
from datetime import date
from functools import cached_property
from pathlib import Path

from evermind.applications.daily_research import Monitor
from evermind.applications.knowledge_hub import Assistant
from evermind.knowledge import Knowledge
from evermind.runtime import Scheduler
from evermind.storage import connect


class Desk:
    def __init__(self, path: Path | str):
        self.db = connect(path)
        try:
            self.kb = Knowledge(self.db)
            self.monitor = Monitor(self.db)
            self.assistant = Assistant(self.db, self.kb, self.monitor)
            self.memory = self.assistant.memory
            self.skills = self.assistant.skills
            self.experience = self.assistant.experience
            self.scheduler = Scheduler(self.db)
        except BaseException:
            self.db.close()
            raise

    @cached_property
    def review(self):
        from evermind.applications.learning_review import LearningReview

        return LearningReview(self.kb, self.assistant, self.db)

    @cached_property
    def interviews(self):
        from evermind.applications.interview import Interview

        return Interview(self.db, self.kb)

    @cached_property
    def projects(self):
        from evermind.applications.project_management import Projects

        return Projects(self.db)

    @cached_property
    def adaptive(self):
        from evermind.applications.adaptive_learning import AdaptiveLearning

        return AdaptiveLearning(self.db)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def tick(self):
        def run_study(job):
            day = job.step("day", lambda: date.today().isoformat())
            # Reports remain dynamic views; a checkpoint must never cache withdrawn text.
            return {
                "day": day,
                "report": self.review.report(day),
                "reminders": self.projects.reminders(day),
            }

        def poll(job):
            rows = self.monitor.poll(due_only=True)
            return {"subscriptions": rows, "report": self.monitor.report()}

        def research(job):
            def submit():
                result = asyncio.run(
                    self.assistant.ask(
                        job.payload["question"],
                        deep=True,
                        interactive=False,
                        session="schedule-" + job.job_id,
                        key=job.run_id,
                    )
                )
                return result["id"]

            return {"run": job.step("submit", submit)}

        def scan(job):
            info = self.kb.import_path(Path(job.payload["directory"]), sync=False)
            return {"changed": sum(r["status"] != "unchanged" for r in info)}

        return self.scheduler.run_due(
            {"review": run_study, "poll": poll, "research": research, "scan": scan}
        )

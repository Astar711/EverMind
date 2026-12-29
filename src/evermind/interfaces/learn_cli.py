"""学习命令只调用本地能力，不执行用户登记的命令文本。"""

from datetime import date
from typing import Annotated

import typer

from evermind.interfaces.common import confirm, desk, emit

Day = Annotated[str, typer.Argument(help="YYYY-MM-DD，留空取今天")]
Yes = Annotated[bool, typer.Option("--yes", "-y", help="明确确认本次修改")]


def register(app: typer.Typer) -> None:
    @app.command()
    def review(ctx: typer.Context, day: Day = "", events: bool = False, corrected: bool = False):
        """按日回顾。--events 查看事件，--corrected 对照今天已知的偏好修订。"""
        service = desk(ctx).review
        day = day or date.today().isoformat()
        if events and corrected:
            raise ValueError("事件明细与修订对照请分开查看")
        emit(ctx, service.events(day) if events else service.report(day, corrected=corrected))

    @app.command()
    def record(
        ctx: typer.Context,
        action: Annotated[str, typer.Argument(help="操作或测试命令，只记录，不会执行")],
        result: Annotated[str, typer.Argument(help="本人观察到的结果")],
        day: str = "",
        status: Annotated[str, typer.Option(help="practice / pass / fail")] = "practice",
        evidence: Annotated[str, typer.Option(help="当前知识库引用编号")] = "",
    ):
        """登记一条实践或自测结果，默认日期为今天。"""
        emit(
            ctx,
            desk(ctx).review.record(
                day or date.today().isoformat(), action, result, status=status, evidence=evidence
            ),
        )

    for name, help_text, setup in (
        ("interview", "从项目笔记出题、作答、追问和复测", _interview),
        ("memory", "管理本人明确登记的偏好和学习目标", _memory),
        ("project", "管理项目、任务、阻塞原因和提醒", _project),
        ("adapt", "按显式反馈评估、确认或回滚推荐策略", _adapt),
    ):
        sub = typer.Typer(no_args_is_help=True, help=help_text)
        setup(sub)
        app.add_typer(sub, name=name)


def _interview(app: typer.Typer):
    @app.command()
    def start(
        ctx: typer.Context,
        topic: Annotated[str, typer.Argument(help="知识主题")] = "",
        role: str = "",
        project: str = "",
    ):
        """用笔记或 PDF 出题。省略主题时参考偏好、薄弱项与学习目标。"""
        emit(ctx, desk(ctx).interviews.start(topic, role, project))

    @app.command("answer")
    def submit(ctx: typer.Context, id: int, answer: str):
        """提交口述答案。显示要点覆盖率、缺漏和证据。"""
        emit(ctx, desk(ctx).interviews.answer(id, answer))

    @app.command()
    def followup(ctx: typer.Context, id: int):
        """基于已完成题目的作答，生成一条追问。"""
        emit(ctx, desk(ctx).interviews.followup(id))

    @app.command()
    def retake(ctx: typer.Context, id: int):
        """复测已完成的独立题目，保留原题和评分依据。"""
        emit(ctx, desk(ctx).interviews.start(retake=id))

    @app.command()
    def show(ctx: typer.Context, id: int):
        """查看题面或已作答的详细反馈。"""
        emit(ctx, desk(ctx).interviews.review(id))

    @app.command()
    def history(ctx: typer.Context):
        """查看过往练习与覆盖率。"""
        emit(ctx, desk(ctx).interviews.history())


def _memory(app: typer.Typer):
    @app.command("set")
    def remember(
        ctx: typer.Context,
        key: str,
        value: str,
        effective: str | None = None,
        until: str | None = None,
        reason: str = "",
    ):
        """记偏好。--effective 首个生效日，--until 首个无效日，--reason 登记依据。"""
        emit(ctx, desk(ctx).memory.set(key, value, effective=effective, until=until, reason=reason))

    @app.command()
    def get(
        ctx: typer.Context,
        key: str,
        valid_on: str | None = None,
        known_on: str | None = None,
        through_version: int | None = None,
        explain: bool = False,
    ):
        """按有效日、知悉日和可选版本读取。--explain 展示选中记录。"""
        memory = desk(ctx).memory
        lookup = memory.lookup if explain else memory.get
        emit(
            ctx, lookup(key, valid_on=valid_on, known_on=known_on, through_version=through_version)
        )

    @app.command()
    def compare(ctx: typer.Context, key: str, day: str, known_on: str | None = None):
        """对照某天当时的偏好和后来补录的内容。"""
        emit(ctx, desk(ctx).memory.compare(key, day, known_on=known_on))

    @app.command("list")
    def current(ctx: typer.Context, valid_on: str | None = None, known_on: str | None = None):
        """列出指定两个时间点下有效的全部记忆，默认今天。"""
        emit(ctx, desk(ctx).memory.current(valid_on=valid_on, known_on=known_on))

    @app.command()
    def history(
        ctx: typer.Context,
        key: Annotated[str, typer.Argument(help="记忆键名")] = "",
        day: Annotated[str | None, typer.Option(help="本地日期 YYYY-MM-DD")] = None,
    ):
        """按键名或 --day 查看偏好变更。两者均省略则查看全部历史。"""
        emit(ctx, desk(ctx).memory.history(key or None, day=day))

    @app.command()
    def rollback(
        ctx: typer.Context,
        key: str,
        version: int,
        yes: Yes = False,
        effective: str | None = None,
        until: str | None = None,
        reason: str = "",
    ):
        """恢复到指定版本。0 表示撤销，仍保留历史。"""
        confirm(yes, f"确认将 {key} 恢复为第 {version} 版？")
        emit(
            ctx,
            desk(ctx).memory.rollback(
                key, version, effective=effective, until=until, reason=reason
            ),
        )


def _project(app: typer.Typer):
    @app.command()
    def create(ctx: typer.Context, name: str, goal: str):
        """建立项目及目标。"""
        emit(ctx, desk(ctx).projects.create(name, goal))

    @app.command()
    def revise(ctx: typer.Context, name: str, goal: str):
        """修订目标，原目标仍可追溯。"""
        emit(ctx, desk(ctx).projects.revise(name, goal))

    @app.command()
    def add(ctx: typer.Context, name: str, title: str, due: str = ""):
        """添加任务。可选截止日期 --due YYYY-MM-DD。"""
        emit(ctx, desk(ctx).projects.add(name, title, due))

    @app.command()
    def update(ctx: typer.Context, id: int, status: str, note: str = ""):
        """调整状态 todo / doing / blocked / done。阻塞时需附 --note 原因。"""
        emit(ctx, desk(ctx).projects.update(id, status, note))

    @app.command()
    def decide(ctx: typer.Context, name: str, text: str):
        """记录一项项目决定。"""
        emit(ctx, desk(ctx).projects.decide(name, text))

    @app.command()
    def show(ctx: typer.Context, name: str):
        """恢复项目目标、任务、阻塞和决策历史。"""
        emit(ctx, desk(ctx).projects.show(name))

    @app.command("list")
    def overview(ctx: typer.Context):
        """查看项目进度总览。"""
        emit(ctx, desk(ctx).projects.list())

    @app.command()
    def reminders(ctx: typer.Context, day: Day = ""):
        """查看已到期、逾期和被阻塞的未完成任务。"""
        emit(ctx, desk(ctx).projects.reminders(day or date.today().isoformat()))


def _adapt(app: typer.Typer):
    @app.command()
    def feedback(
        ctx: typer.Context,
        topic: str,
        useful: Annotated[bool, typer.Option("--useful/--not-useful", help="主题有无帮助")],
        note: str = "",
    ):
        """追加一条明确的主题反馈，不能自动生效。"""
        emit(ctx, desk(ctx).adaptive.feedback(topic, useful, note))

    @app.command()
    def propose(ctx: typer.Context):
        """保留各主题最后一次反馈，离线评估新的默认选题策略。"""
        emit(ctx, desk(ctx).adaptive.propose())

    @app.command()
    def apply(ctx: typer.Context, id: int, yes: Yes = False):
        """明确授权一项通过评估、未过期的选题策略。"""
        service = desk(ctx).adaptive
        proposal = next((row for row in service.history() if row["id"] == id), None)
        if proposal is None:
            raise ValueError("找不到候选策略")
        confirm(yes, f"确认让第 {id} 号策略优先选择主题「{proposal['topic']}」？")
        emit(ctx, service.apply(id, confirmed=True))

    @app.command()
    def history(ctx: typer.Context):
        """回看个人反馈、候选评估和策略变更。"""
        service = desk(ctx).adaptive
        emit(
            ctx,
            {
                "feedback": service.feedback_history(),
                "proposals": service.history(),
                "revisions": service.revisions(),
            },
        )

    @app.command()
    def current(ctx: typer.Context):
        """查看当前选题策略。"""
        emit(ctx, desk(ctx).adaptive.current())

    @app.command()
    def rollback(ctx: typer.Context, yes: Yes = False):
        """恢复上一次选题策略。"""
        confirm(yes, "确认回滚选题策略？")
        emit(ctx, desk(ctx).adaptive.rollback())

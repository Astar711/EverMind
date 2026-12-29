"""T00 CLI 入口的最小测试。"""

from typer.testing import CliRunner

from evermind import __version__
from evermind.__main__ import app

runner = CliRunner()


def test_help_shows_usage() -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "EverMind" in result.output
    assert "--version" in result.output


def test_version_flag_prints_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"evermind {__version__}"

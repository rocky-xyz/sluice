import re

import pytest
import typer
from typer.testing import CliRunner

from sluice import cli

runner = CliRunner()

# Typer colours its help whenever GITHUB_ACTIONS is set, so CI output carries
# ANSI codes between the words; the help tests read it with them removed.
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def unstyle(text: str) -> str:
    return ANSI.sub("", text)


def test_sluice_alone_without_a_terminal_shows_the_help():
    result = runner.invoke(cli.app, [], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    assert "Run `sluice` alone in a terminal" in unstyle(result.output)


def test_the_developer_session_is_gone():
    result = runner.invoke(cli.app, ["--dev"])
    assert result.exit_code == 2
    assert "No such option" in unstyle(result.output)


def test_a_missing_key_stops_the_session_before_any_question(monkeypatch, capsys):
    for key in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    asked = []
    monkeypatch.setattr("sluice.session.flow.ask", lambda *a, **k: asked.append(1))
    with pytest.raises(typer.Exit) as stopped:
        cli._session()
    assert stopped.value.exit_code == 2
    assert "Cannot run the council: ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert asked == []


def test_analyze_and_configure_are_gone():
    for name in ("analyze", "configure"):
        result = runner.invoke(cli.app, [name])
        assert result.exit_code == 2
        assert "No such command" in result.output


def test_the_version_still_answers():
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0 and result.output.startswith("sluice ")

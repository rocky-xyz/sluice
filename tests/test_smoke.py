import tomllib
from pathlib import Path

from typer.testing import CliRunner

import sluice
from sluice.cli import app


def test_version_flag():
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert sluice.__version__ in result.output


def test_the_package_is_built_with_the_version_it_reports():
    project = Path(__file__).parent.parent / "pyproject.toml"
    assert tomllib.loads(project.read_text())["project"]["version"] == sluice.__version__

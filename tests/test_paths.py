"""Where data and configs are found (docs/specs/19, task 20.1)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sluice import paths

REPO = Path(__file__).parent.parent


def in_a_new_process(cwd: Path, code: str, **env: str) -> str:
    """`code`'s output, run where the constants are computed afresh."""
    clean = {k: v for k, v in os.environ.items() if k != paths.ENV_HOME}
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, env=clean | {"PYTHONPATH": str(REPO)} | env,
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return done.stdout.strip()


def test_sluice_home_comes_first(tmp_path):
    assert paths.find_home({"SLUICE_HOME": str(tmp_path)}, REPO) == tmp_path
    assert paths.find_home({"SLUICE_HOME": "~/x"}, REPO) == Path.home() / "x"


def test_a_checkout_is_its_own_home_unless_told_otherwise():
    assert paths.find_home({}, REPO) == REPO
    assert paths.find_home({"SLUICE_HOME": " "}, REPO) == REPO


def test_anywhere_else_the_home_is_in_the_user_s_directory(tmp_path):
    assert paths.find_home({}, tmp_path) == Path.home() / ".sluice"
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "other"\n')
    assert paths.find_home({}, tmp_path) == Path.home() / ".sluice"
    (tmp_path / "pyproject.toml").write_text("not toml [")
    assert paths.find_home({}, tmp_path) == Path.home() / ".sluice"


def test_in_a_checkout_the_paths_are_what_they_always_were():
    code = (
        "from sluice import paths as p; from sluice.news.freshness import PULL;"
        "print(p.ENV_FILE, p.NEWS_DB, p.COLLECTED, p.LOCAL_RAW, p.STATEMENTS, p.PRICES_DB,"
        "p.LLM_CACHE_DB, p.CHECKPOINTS_DB, p.SESSIONS, p.LAST_SESSION, p.COUNCIL_ARCHIVE,"
        "p.COUNCIL_SCORES, p.CONFIGS, sep='\\n'); print(PULL)"
    )
    assert in_a_new_process(REPO, code).splitlines() == [
        ".env", "data/news.db", "data/raw", "data/local/raw", "data/local/raw/alphavantage",
        "data/local/prices.db", "data/local/llm_cache.db", "data/local/checkpoints.db",
        "data/local/sessions", "data/local/session-last.json",
        "data/local/council/archive.jsonl", "data/local/council/scores.md", "configs",
        "git -C data pull && sluice news import",
    ]  # fmt: skip


def test_with_sluice_home_every_store_is_made_there_and_none_in_the_current_directory(tmp_path):
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    cwd.mkdir()
    code = (
        "from sluice import paths; from sluice.agents.cache import CallCache;"
        "from sluice.agents.graph import open_checkpointer; from sluice.news.store import NewsStore;"
        "from sluice.prices.store import PriceStore; from sluice.session.flow import Plan, save_last;"
        "NewsStore(paths.NEWS_DB); PriceStore(); CallCache(); open_checkpointer();"
        "save_last(Plan('KO', 'v1'))"
    )
    in_a_new_process(cwd, code, SLUICE_HOME=str(home))
    assert list(cwd.iterdir()) == []
    made = {str(p.relative_to(home)) for p in home.rglob("*") if p.is_file()}
    assert made >= {
        "data/news.db", "data/local/prices.db", "data/local/llm_cache.db",
        "data/local/checkpoints.db", "data/local/session-last.json",
    }  # fmt: skip


def test_keys_are_read_from_the_home_s_env_file(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("SLUICE_TEST_KEY=from-home\n")
    code = (
        "import os; from typer.testing import CliRunner; from sluice.cli import app;"
        "CliRunner().invoke(app, []); print(os.environ.get('SLUICE_TEST_KEY'))"
    )
    assert in_a_new_process(tmp_path, code, SLUICE_HOME=str(home)) == "from-home"


def test_configs_come_from_the_checkout_then_the_package(tmp_path):
    packaged = tmp_path / "_configs"
    assert paths.find_configs(REPO, packaged) == REPO / "configs"
    # an editable install run from elsewhere has nothing packaged
    assert paths.find_configs(tmp_path, packaged) == REPO / "configs"
    packaged.mkdir()
    assert paths.find_configs(tmp_path, packaged) == packaged


def test_no_module_writes_a_data_path_of_its_own():
    for source in (REPO / "sluice").rglob("*.py"):
        assert 'Path("data' not in source.read_text(), source


def test_the_home_is_made_when_missing(tmp_path):
    assert paths.home_problem(tmp_path / "a" / "b") is None
    assert (tmp_path / "a" / "b").is_dir()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write anywhere")
def test_a_home_that_cannot_be_written_says_where_and_why(tmp_path):
    tmp_path.chmod(0o500)
    try:
        assert paths.home_problem(tmp_path) == (
            f"cannot write to the data directory {tmp_path}: permission denied"
        )
        assert paths.home_problem(tmp_path / "x") == (
            f"cannot create the data directory {tmp_path / 'x'}: Permission denied"
        )
    finally:
        tmp_path.chmod(0o700)

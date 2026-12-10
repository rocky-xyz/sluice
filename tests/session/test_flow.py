import json

import pytest
from rich.console import Console

from sluice.session import flow
from sluice.session.flow import Plan


@pytest.mark.parametrize("text, ok", [
    ("NVDA", True), ("nvda ", True), ("BRK.B", True), ("BF-B", True),
    ("", False), ("123", False), ("TOOLONGTICKER", False), ("NV DA", False),
])  # fmt: skip
def test_tickers(text, ok):
    assert (flow.ticker_problem(text) is None) is ok


def test_the_universe_is_the_study_s():
    assert not flow.outside_universe("nvda")
    assert flow.outside_universe("PLTR")


def test_the_last_ticker_comes_back_when_it_is_still_a_ticker(tmp_path):
    path = tmp_path / "last.json"
    flow.save_last(Plan("NVDA", "v1"), path)
    assert flow.load_last(path) == {"ticker": "NVDA"}
    path.write_text(json.dumps({"ticker": "1"}))
    assert flow.load_last(path) == {}
    path.write_text("{broken")
    assert flow.load_last(path) == {}
    assert flow.load_last(tmp_path / "missing.json") == {}


def test_only_the_remembered_ticker_changes(tmp_path):
    path = tmp_path / "last.json"
    path.write_text(json.dumps({"ticker": "NVDA", "mode": "backtest", "config": "v2"}))
    flow.save_last(Plan("AMD", "v1"), path)
    assert json.loads(path.read_text()) == {"ticker": "AMD", "mode": "backtest", "config": "v2"}
    fresh = tmp_path / "fresh.json"
    flow.save_last(Plan("KO", "v1"), fresh)
    assert json.loads(fresh.read_text()) == {"ticker": "KO"}


def test_the_welcome_draws():
    console = Console(record=True, width=100)
    flow.welcome(console)
    text = console.export_text()
    assert "not trading advice" in text and "multi-model council" in text
    assert "debate" not in text

"""`sluice council run` (docs/specs/18): the checks before it, the runs, the end. Fake models only."""

import json
import threading
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from typer.testing import CliRunner

from sluice.agents import council_archive
from sluice.agents.council import run_council
from sluice.cli import app
from sluice.costs import Tally
from sluice.fundamentals.store import FundamentalsStore
from sluice.news.freshness import Freshness
from sluice.prices.store import PriceStore
from sluice.session import batch
from sluice.session.deps import one_at_a_time
from tests.agents.fakes import CLOSE, DAY, article
from tests.agents.test_council import COUNCIL, Panel, council
from tests.fundamentals.statements import stock
from tests.prices.series import series

FRESH = Freshness(unimported=(), stale=False, newest=CLOSE, age=timedelta(hours=1))
# Monday 2026-11-30 after the close: 21:30 UTC is 16:30 Eastern
EVENING = datetime(2026, 11, 30, 21, 30, tzinfo=UTC)


def fine(_ticker):
    return lambda _council: None


def check(tickers, now=EVENING, statements=None, news=FRESH, confirmed=True, **changes):
    imported = []
    answers = [news, *([FRESH] if news.unimported else [])]
    kwargs = {
        "statements": statements or FundamentalsStore("/nonexistent"),
        "news": lambda: answers.pop(0) if len(answers) > 1 else answers[0],
        "import_news": lambda: imported.append(1) or "Imported 3 new news items.",
        "history": fine,
        "confirmed": confirmed,
    } | changes
    result = batch.preflight(tickers, now, COUNCIL, **kwargs)
    return result, imported


# --- before any model is asked ---


def test_tickers_are_canonical_and_each_runs_once():
    assert batch.unique_tickers("nvda, AMD,NVDA,,brk.b") == ["NVDA", "AMD", "BRK.B"]


@pytest.mark.parametrize("moment, open_", [
    (datetime(2026, 11, 30, 15, 0, tzinfo=UTC), True),  # 10:00 Eastern
    (datetime(2026, 11, 30, 21, 0, tzinfo=UTC), False),  # the close itself
    (datetime(2026, 11, 27, 17, 30, tzinfo=UTC), True),  # 12:30 on the day after Thanksgiving
    (datetime(2026, 11, 27, 18, 0, tzinfo=UTC), False),  # its early close, 13:00
    (datetime(2026, 11, 28, 16, 0, tzinfo=UTC), False),  # Saturday
])  # fmt: skip
def test_no_batch_starts_during_the_session(moment, open_):
    reason = batch.market_open(moment)
    assert (reason is not None) == open_
    if open_ and moment.day == 27:
        assert "open until 13:00 ET (18:00 UTC)" in reason


def test_during_the_session_nothing_else_is_checked():
    waiting = Freshness(("yahoo",), False, CLOSE, timedelta(hours=1))
    result, imported = check(["NVDA"], now=datetime(2026, 11, 30, 15, 0, tzinfo=UTC), news=waiting)
    assert len(result.problems) == 1 and "session is open" in result.problems[0]
    assert imported == []


@pytest.mark.parametrize("today, stale", [(date(2026, 11, 28), False), (date(2026, 11, 29), True)])
def test_statements_are_stale_152_days_after_the_latest_quarter(tmp_path, today, stale):
    statements = FundamentalsStore(tmp_path)
    stock(statements, "AMD")  # the latest quarter ends 2026-06-30
    found = batch.stale_statements("AMD", today, statements)
    assert found == (date(2026, 6, 30) if stale else None)


def test_stale_statements_refuse_with_the_command_to_fetch_them(tmp_path):
    statements = FundamentalsStore(tmp_path)
    stock(statements, "AMD")
    stock(statements, "KO")
    result, _ = check(["AMD", "NVDA", "KO"], statements=statements)
    assert result.problems == [
        "AMD: the latest stored quarter ends 2026-06-30.",
        "KO: the latest stored quarter ends 2026-06-30.",
        (
            "Fetch newer statements first: sluice fundamentals fetch --refresh --tickers AMD,KO "
            f"({batch.QUOTA})."
        ),
    ]  # NVDA has none: the run fetches them, as an interactive one does


def test_with_yes_collected_news_is_imported_and_checked_again():
    waiting = Freshness(("yahoo",), False, CLOSE, timedelta(hours=1))
    result, imported = check(["NVDA"], news=waiting)
    assert imported == [1]
    assert result.problems == [] and result.notes == ["Imported 3 new news items."]


def test_without_yes_nothing_is_imported_but_it_is_said():
    waiting = Freshness(("yahoo",), False, CLOSE, timedelta(hours=1))
    result, imported = check(["NVDA"], news=waiting, confirmed=False)
    assert imported == []
    assert result.problems == []
    assert result.notes == ["With --yes, yahoo news is imported first."]


def test_stale_news_refuses_with_the_command_to_run():
    old = Freshness((), True, CLOSE, timedelta(hours=30))
    result, _ = check(["NVDA"], news=old)
    assert (
        len(result.problems) == 1 and "git -C data pull && sluice news import" in result.problems[0]
    )


def test_the_benchmark_a_bad_ticker_and_a_short_history_are_refused():
    def history(ticker):
        return lambda _c: "too short a price history: 12 days" if ticker == "NEW" else None

    result, _ = check(["SPY", "N@", "NEW", "NVDA"], history=history)
    assert result.problems == [
        "SPY: SPY is the benchmark its scenarios are measured against.",
        "N@: not a ticker such as NVDA or BRK.B.",
        "NEW: too short a price history: 12 days.",
    ]
    assert result.notes == ["NEW is outside the research universe; it runs all the same."]


def test_one_at_a_time_lets_one_thread_in():
    import time

    inside, most = [0], [0]

    def call():
        inside[0] += 1
        most[0] = max(most[0], inside[0])
        time.sleep(0.01)
        inside[0] -= 1

    guarded = one_at_a_time(call)
    threads = [threading.Thread(target=guarded) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most[0] == 1


# --- the runs ---


@pytest.fixture
def two(tmp_path, stocked):
    """NVDA and AMD with prices, statements and news; NOPE with nothing at all."""
    # story 1 names AMD too: the fake members cite N1 whatever the ticker
    stocked.add([article(1, CLOSE - timedelta(days=2)).model_copy(update={"tickers": ["AMD"]})])
    with PriceStore(tmp_path / "prices.db") as prices:
        prices.replace("NVDA", series(DAY, 260, drift=0.002))
        prices.replace("AMD", series(DAY, 260, drift=0.003))
        prices.replace("SPY", series(DAY, 260, drift=0.001))
    stock(FundamentalsStore(tmp_path / "statements"), "AMD")
    return stocked


def run(store, tmp_path, model, tickers, workers=2, run=run_council, origin="scheduled"):
    graph = council(store, tmp_path, model)
    console = Console(record=True, width=150)
    result = batch.run_batch(
        graph, COUNCIL, tickers, CLOSE, console, workers, origin=origin,
        sessions=tmp_path / "sessions", archive=tmp_path / "archive.jsonl", run=run,
    )  # fmt: skip
    return result, console.export_text()


def test_one_failing_ticker_leaves_the_others_alone(two, tmp_path):
    result, text = run(two, tmp_path, Panel(), ["NVDA", "NOPE", "AMD"])
    assert sorted(d.ticker for d in result.done) == ["AMD", "NOPE", "NVDA"]
    assert result.failed == ["NOPE"]
    archived = [json.loads(line) for line in (tmp_path / "archive.jsonl").read_text().splitlines()]
    assert sorted(r["ticker"] for r in archived) == ["AMD", "NVDA"]
    assert {r["decision_time"] for r in archived} == {CLOSE.isoformat()}
    assert len(list((tmp_path / "sessions").iterdir())) == 3  # the failed one is saved too
    assert "NOPE   failed: " in text
    assert "NVDA   overweight 0.55 · up 0.30" in text


def test_a_run_that_raises_is_a_failure_like_any_other(two, tmp_path):
    def explode(graph, c, ticker, when):
        if ticker == "AMD":
            raise RuntimeError("the network went away")
        return run_council(graph, c, ticker, when)

    result, text = run(two, tmp_path, Panel(), ["NVDA", "AMD"], run=explode)
    assert result.failed == ["AMD"]
    assert "AMD    failed: RuntimeError: the network went away" in text


def test_the_batch_asks_the_models_what_an_interactive_run_asks(two, tmp_path):
    (tmp_path / "alone").mkdir()
    (tmp_path / "batch").mkdir()
    alone = Panel()
    run_council(council(two, tmp_path / "alone", alone), COUNCIL, "NVDA", CLOSE)
    batched = Panel()
    run(two, tmp_path / "batch", batched, ["NVDA"])

    def asked(model):
        return sorted((role, r.model_dump_json()) for role, r in model.requests)

    assert asked(batched) == asked(alone)
    assert len(asked(alone)) == 3 * 2 + 3 + 1  # analysts twice, three members, the chair


def test_ctrl_c_runs_out_what_started_and_cancels_the_rest(two, tmp_path):
    """One worker: NVDA finishes, AMD has started, KO waits; Ctrl-C comes as NVDA's line prints."""
    amd_started, release, calls = threading.Event(), threading.Event(), []

    def slow_amd(graph, c, ticker, when):
        calls.append(ticker)
        if ticker == "AMD":
            amd_started.set()
            release.wait(5)
        return run_council(graph, c, ticker, when)

    class Interrupted(Console):
        def print(self, *objects, **kwargs):
            text = str(objects[0])
            if text.startswith("NVDA"):
                amd_started.wait(5)
                raise KeyboardInterrupt
            if text.startswith("Stopping"):
                release.set()
            super().print(*objects, **kwargs)

    console = Interrupted(record=True, width=150)
    result = batch.run_batch(
        council(two, tmp_path, Panel()), COUNCIL, ["NVDA", "AMD", "KO"], CLOSE, console, 1, origin="scheduled",
        sessions=tmp_path / "sessions", archive=tmp_path / "archive.jsonl", run=slow_amd,
    )  # fmt: skip
    assert result.stopped
    assert [d.ticker for d in result.done] == ["NVDA", "AMD"]
    assert result.not_run == ["KO"]
    assert calls == ["NVDA", "AMD"]
    assert "Stopping: waiting for AMD to finish" in console.export_text()


# --- the end ---


def test_the_summary_names_what_to_run_again(two, tmp_path):
    result = batch.Batch(
        done=[batch.Done("NVDA", None, "x", None, False)], not_run=["AMD"], stopped=True
    )
    when = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    lines = batch.summary(result, Tally(), when, when, workers=3, origin="on_demand")
    assert lines[0] == "0 rated, 1 failed, 1 not run (stopped)."
    assert lines[-1].endswith("sluice council run --tickers NVDA,AMD --workers 3 --yes")
    lines = batch.summary(result, Tally(), when, when, workers=3, origin="scheduled")
    assert lines[-1].endswith("--tickers NVDA,AMD --workers 3 --scheduled --yes")


# --- the command ---


def test_the_command_refuses_without_keys(monkeypatch):
    for key in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr("sluice.cli.load_dotenv", lambda path: None)
    result = CliRunner().invoke(app, ["council", "run"])
    assert result.exit_code == 2
    assert "not set" in result.output


@pytest.fixture
def command(monkeypatch):
    """`sluice council run` with keys and a passing preflight; the runs asked for are recorded."""
    for key in ("DEEPSEEK_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "fake")
    monkeypatch.setattr("sluice.cli.load_dotenv", lambda path: None)
    checked = batch.Preflight(["NVDA"])
    monkeypatch.setattr(batch, "preflight", lambda *a, **k: checked)
    monkeypatch.setattr("sluice.agents.graph.open_checkpointer", lambda **k: MagicMock())
    monkeypatch.setattr("sluice.session.deps.session_deps", lambda *a: MagicMock())
    monkeypatch.setattr("sluice.agents.council.build_council_graph", lambda *a: None)
    asked = []

    def run_batch(*args, origin):
        asked.append(origin)
        return batch.Batch()

    monkeypatch.setattr(batch, "run_batch", run_batch)

    def invoke(*options):
        result = CliRunner().invoke(app, ["council", "run", *options], env={"COLUMNS": "200"})
        return result, asked

    return invoke, checked


def test_without_yes_no_model_is_asked_and_the_origin_is_said(command):
    invoke, _ = command
    result, asked = invoke()
    assert result.exit_code == 0 and asked == []
    assert "Archived as on demand" in result.output
    result, asked = invoke("--scheduled")
    assert result.exit_code == 0 and asked == []
    assert "Archived as scheduled" in result.output


def test_a_failed_check_runs_nothing_even_with_yes(command):
    invoke, checked = command
    checked.problems.append("The New York session is open.")
    result, asked = invoke("--yes")
    assert result.exit_code == 2 and asked == []
    assert "Nothing run." in result.output


def test_a_batch_is_on_demand_unless_it_is_said_to_be_scheduled(command):
    invoke, _ = command
    invoke("--yes")
    _, asked = invoke("--yes", "--scheduled")
    assert asked == ["on_demand", "scheduled"]


@pytest.mark.parametrize("origin", ["scheduled", "on_demand"])
def test_the_archive_keeps_a_batch_s_origin(two, tmp_path, origin):
    run(two, tmp_path, Panel(), ["NVDA"], origin=origin)
    assert json.loads((tmp_path / "archive.jsonl").read_text())["origin"] == origin


def test_archive_lines_of_a_batch_are_scored_like_any_other(two, tmp_path):
    run(two, tmp_path, Panel(), ["NVDA"])
    line = json.loads((tmp_path / "archive.jsonl").read_text())
    assert council_archive.archived(line["run_id"], tmp_path / "archive.jsonl")
    assert set(line) >= {"bands", "members", "aggregate", "chair", "decision_time"}

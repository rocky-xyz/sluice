"""How fresh the news store is before a decision made now (docs/specs/14, task 15.1)."""

import itertools
import json
from datetime import UTC, datetime, timedelta

import pytest
from rich.console import Console

from sluice.news import freshness
from sluice.news.freshness import PULL, judge, newest_collected
from sluice.news.models import NewsItem
from sluice.news.store import NewsStore
from sluice.session import flow

NOW = datetime(2026, 12, 2, 16, 0, tzinfo=UTC)
HOUR = timedelta(hours=1)


def at(hours_ago: float) -> datetime:
    return NOW - hours_ago * HOUR


# --- judging ---


def test_everything_imported_and_recent_is_fresh():
    both = {"finnhub": at(2), "yfinance": at(2)}
    state = judge(both, both, NOW)
    assert state.fresh and state.problems() == []


def test_a_source_collected_after_the_store_is_not_imported():
    state = judge({"finnhub": at(2), "yfinance": at(2)}, {"finnhub": at(5), "yfinance": at(2)}, NOW)
    assert state.unimported == ("finnhub",) and not state.stale
    assert state.problems() == [
        "data/raw holds finnhub news the news store lacks: run sluice news import first."
    ]


def test_yahoo_collected_live_does_not_hide_finnhub_not_imported():
    # a decision made now wrote fresh Yahoo items straight into the store
    state = judge(
        {"finnhub": at(3), "yfinance": at(3)}, {"finnhub": at(30), "yfinance": at(0)}, NOW
    )
    assert state.unimported == ("finnhub",)


def test_a_source_the_store_never_had_is_not_imported():
    assert judge({"finnhub": at(1)}, {}, NOW).unimported == ("finnhub",)


def test_a_collection_older_than_a_day_needs_a_pull():
    both = {"finnhub": at(25), "yfinance": at(26)}
    state = judge(both, both, NOW)
    assert state.stale and not state.unimported
    assert state.problems() == [
        f"The newest collected news is from 2026-12-01 15:00 UTC, 25 hours ago: run {PULL} first."
    ]


def test_exactly_a_day_old_is_still_fresh():
    both = {"finnhub": at(24)}
    assert judge(both, both, NOW).fresh


def test_not_imported_and_not_pulled_are_both_said():
    state = judge({"finnhub": at(30)}, {"finnhub": at(40)}, NOW)
    assert state.unimported == ("finnhub",) and state.stale
    assert len(state.problems()) == 2


def test_without_an_archive_the_store_s_newest_item_decides():
    old = judge({}, {"yfinance": at(30)}, NOW)
    assert old.stale and not old.archive and not old.unimported
    assert old.problems()[0].endswith("run sluice news collect first.")
    assert judge({}, {"yfinance": at(3)}, NOW).fresh


def test_an_empty_store_without_an_archive_says_so():
    assert judge({}, {}, NOW).problems() == [
        "The news store is empty: run sluice news collect first."
    ]


# --- reading the archive and the store ---


def _write(folder, name, *fetched: str):
    folder.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"ticker": "NVDA", "fetched_at": f, "raw": {}}) for f in fetched]
    (folder / name).write_text("".join(line + "\n" for line in lines))


def test_the_newest_record_is_the_last_line_of_the_newest_file(tmp_path):
    _write(tmp_path / "finnhub", "2026-11-30.jsonl", "2026-11-30T23:00:00+00:00")
    _write(tmp_path / "finnhub", "2026-12-01.jsonl", "2026-12-01T09:00:00+00:00",
           "2026-12-01T16:09:42.146516+00:00")  # fmt: skip
    _write(tmp_path / "yfinance", "2026-12-01.jsonl")  # empty: the day before counts
    _write(tmp_path / "yfinance", "2026-11-29.jsonl", "2026-11-29T10:00:00+00:00")
    assert newest_collected(tmp_path) == {
        # to the second, as the store keeps fetch times
        "finnhub": datetime(2026, 12, 1, 16, 9, 42, tzinfo=UTC),
        "yfinance": datetime(2026, 11, 29, 10, 0, tzinfo=UTC),
    }


def test_no_archive_gives_nothing(tmp_path):
    assert newest_collected(tmp_path / "missing") == {}


def _item(n: int, source: str, fetched: datetime) -> NewsItem:
    return NewsItem(
        title=f"Story {n}", summary=None, source=source, publisher="Reuters", tickers=["NVDA"],
        url=f"https://example.com/{n}", published_at=fetched - HOUR, fetched_at=fetched,
    )  # fmt: skip


def test_the_store_knows_each_source_s_newest_fetch(tmp_path):
    with NewsStore(tmp_path / "news.db") as store:
        assert store.newest_fetched() == {}
        store.add([_item(1, "finnhub", at(5)), _item(2, "finnhub", at(3)),
                   _item(3, "yfinance", at(1))])  # fmt: skip
        assert store.newest_fetched() == {"finnhub": at(3), "yfinance": at(1)}


def test_an_archive_just_imported_is_fresh(tmp_path):
    fetched = "2026-12-02T14:00:00.500000+00:00"
    _write(tmp_path / "raw" / "finnhub", "2026-12-02.jsonl", fetched)
    with NewsStore(tmp_path / "news.db") as store:
        store.add([_item(1, "finnhub", datetime(2026, 12, 2, 14, 0, tzinfo=UTC))])
    assert freshness.check(NOW, tmp_path / "raw", tmp_path / "news.db").fresh


# --- the session's questions ---


class Answers:
    def __init__(self, *answers: bool):
        self.answers, self.asked = list(answers), []

    def __call__(self, question: str, default: bool) -> bool:
        self.asked.append((question, default))
        return self.answers.pop(0)


def _checks(*states):
    states = list(states)
    return lambda: states.pop(0) if len(states) > 1 else states[0]


FRESH = judge({"finnhub": at(1)}, {"finnhub": at(1)}, NOW)
UNIMPORTED = judge({"finnhub": at(1)}, {"finnhub": at(9)}, NOW)
NOT_PULLED = judge({"finnhub": at(30)}, {"finnhub": at(30)}, NOW)


def test_fresh_news_asks_nothing():
    confirm, imported = Answers(), []
    assert flow.news_check(Console(), confirm, _checks(FRESH), lambda: imported.append(1)) == []
    assert confirm.asked == [] and imported == []


def test_news_not_imported_is_imported_on_yes_and_checked_again():
    confirm, imported = Answers(True), []

    def do_import():
        imported.append(1)
        return "Imported 12 new news items from data/raw."

    console = Console(record=True, width=100)
    assert flow.news_check(console, confirm, _checks(UNIMPORTED, FRESH), do_import) == []
    assert confirm.asked == [("Import the new news now? (about 10 seconds)", True)]
    assert imported == [1] and "Imported 12 new" in console.export_text()


def test_no_to_the_import_leaves_the_store_and_reports_it():
    confirm, imported = Answers(False), []
    problems = flow.news_check(Console(), confirm, _checks(UNIMPORTED), lambda: imported.append(1))
    assert imported == []
    assert problems == UNIMPORTED.problems()


def test_an_import_that_fails_is_said_and_the_news_stays_stale():
    def broken():
        raise OSError("disk full")

    console = Console(record=True, width=100)
    problems = flow.news_check(console, Answers(True), _checks(UNIMPORTED), broken)
    assert "Import failed: disk full" in console.export_text()
    assert problems == UNIMPORTED.problems()


def test_a_missing_pull_is_only_reported():
    confirm, imported = Answers(), []
    problems = flow.news_check(Console(), confirm, _checks(NOT_PULLED), lambda: imported.append(1))
    assert confirm.asked == [] and imported == []  # no import offered, and git is never run
    assert problems == [
        f"The newest collected news is from 2026-12-01 10:00 UTC, 30 hours ago: run {PULL} first."
    ]


@pytest.mark.parametrize("mode, checked", [("adhoc", True), ("backtest", False)])
def test_only_a_decision_made_now_checks_the_news(mode, checked):
    assert flow.checks_news(mode) is checked


# --- import marks (docs/specs/15: live collection must not hide an archive not imported) ---


_ids = itertools.count(1)


def _finnhub_raw(n: int, fetched: str) -> dict:
    stamp = int(datetime.fromisoformat(fetched).timestamp()) - 3600
    return {
        "category": "company", "datetime": stamp, "headline": f"Story {n}", "id": n,
        "image": "", "related": "NVDA", "source": "Reuters", "summary": "",
        "url": f"https://example.com/finnhub/{n}",
    }  # fmt: skip


def _write_finnhub(raw, *fetched: str):
    folder = raw / "finnhub"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "2026-12-02.jsonl").open("a") as out:
        for f in fetched:
            record = {"ticker": "NVDA", "fetched_at": f, "raw": _finnhub_raw(next(_ids), f)}
            out.write(json.dumps(record) + "\n")


def test_importing_the_archive_marks_how_far_it_was_imported(tmp_path):
    raw = tmp_path / "raw"
    _write_finnhub(raw, "2026-12-02T10:00:00+00:00", "2026-12-02T14:00:00.700000+00:00")
    with NewsStore(tmp_path / "news.db") as store:
        assert store.import_marks() == {}
        freshness.import_directory(raw, store, raw)
        assert store.import_marks() == {"finnhub": datetime(2026, 12, 2, 14, 0, tzinfo=UTC)}


def test_importing_another_directory_marks_nothing(tmp_path):
    other = tmp_path / "local" / "raw"
    _write_finnhub(other, "2026-12-02T14:00:00+00:00")
    with NewsStore(tmp_path / "news.db") as store:
        freshness.import_directory(other, store, tmp_path / "raw")
        assert store.import_marks() == {}


def test_live_collection_does_not_hide_an_archive_not_imported(tmp_path):
    raw, db = tmp_path / "raw", tmp_path / "news.db"
    _write_finnhub(raw, "2026-12-02T10:00:00+00:00")
    with NewsStore(db) as store:
        freshness.import_directory(raw, store, raw)
        store.add([_item(1, "finnhub", at(0.5))])  # a decision made now fetched Finnhub live
    _write_finnhub(raw, "2026-12-02T14:00:00+00:00")  # pulled, not imported
    state = freshness.check(NOW, raw, db)
    assert state.unimported == ("finnhub",)
    freshness.import_collected(raw, db)
    assert freshness.check(NOW, raw, db).fresh


def test_without_a_mark_the_store_s_newest_fetch_decides_as_before(tmp_path):
    raw, db = tmp_path / "raw", tmp_path / "news.db"
    _write_finnhub(raw, "2026-12-02T14:00:00+00:00")
    with NewsStore(db) as store:
        store.add([_item(1, "finnhub", datetime(2026, 12, 2, 13, 0, tzinfo=UTC))])
    assert freshness.check(NOW, raw, db).unimported == ("finnhub",)
    with NewsStore(db) as store:
        store.add([_item(2, "finnhub", datetime(2026, 12, 2, 14, 0, tzinfo=UTC))])
    assert freshness.check(NOW, raw, db).fresh


def test_a_store_made_before_marks_gains_the_table_empty(tmp_path):
    import sqlite3

    db = tmp_path / "news.db"
    with NewsStore(db) as store:
        store.add([_item(1, "finnhub", at(1))])
    with sqlite3.connect(db) as conn:
        conn.execute("DROP TABLE import_marks")
    with NewsStore(db) as store:
        assert store.import_marks() == {}
        assert store.newest_fetched() == {"finnhub": at(1)}

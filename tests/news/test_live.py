"""News collected live for a decision made now (docs/specs/15, 19; tasks 16.1, 20.3)."""

import json
from datetime import UTC, date, datetime, timedelta

import pytest

from sluice.news import live
from sluice.news.finnhub import FinnhubError
from sluice.news.store import NewsStore

NOW = datetime(2026, 12, 2, 16, 58, tzinfo=UTC)
LATER = datetime(2027, 1, 1, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    with NewsStore(tmp_path / "news.db") as s:
        yield s


def yahoo_items(ticker: str) -> list[dict]:
    body = {
        "title": f"{ticker} headline from Yahoo",
        "pubDate": "2026-12-02T14:20:00Z",
        "provider": {"displayName": "Reuters"},
        "canonicalUrl": {"url": f"https://example.com/yahoo/{ticker}"},
    }
    return [{"id": "feed-1", "content": body}]


def yahoo_down(ticker: str) -> list[dict]:
    raise RuntimeError("*** YAHOO! FINANCE IS CURRENTLY DOWN! ***")


class Finnhub:
    def __init__(self, error: Exception | None = None):
        self.asked: list[tuple[str, str]] = []
        self.error = error

    def __call__(self, ticker: str, day: date) -> list[dict]:
        self.asked.append((ticker, day.isoformat()))
        if self.error is not None:
            raise self.error
        stamp = int(datetime(day.year, day.month, day.day, 12, tzinfo=UTC).timestamp())
        return [
            {
                "category": "company", "datetime": stamp, "headline": f"{ticker} on {day}",
                "id": day.toordinal(), "related": ticker, "source": "Reuters", "summary": "",
                "url": f"https://example.com/finnhub/{ticker}/{day}",
            }
        ]  # fmt: skip


def collection(tmp_path, hours_old: float, source: str = "finnhub") -> None:
    """The scheduled collection's archive, its newest record this old."""
    folder = tmp_path / "collected" / source
    folder.mkdir(parents=True)
    fetched = (NOW - timedelta(hours=hours_old)).isoformat()
    record = {"ticker": "NVDA", "fetched_at": fetched, "raw": {}}
    (folder / f"{fetched[:10]}.jsonl").write_text(json.dumps(record) + "\n")


def run(store, tmp_path, ticker, finnhub, yahoo=yahoo_items, lookback_days=14):
    return live.collect(
        ticker, NOW, lookback_days, store, finnhub,
        yahoo_fetch=yahoo, raw_dir=tmp_path / "raw",
        collected=tmp_path / "collected", now=lambda: NOW,
    )  # fmt: skip


def test_a_ticker_outside_the_collection_gets_finnhub_over_the_news_window(store, tmp_path):
    finnhub = Finnhub()
    assert run(store, tmp_path, "ant", finnhub) == []

    # 14 days before the decision, to today: 15 days, one request each
    first = (NOW - timedelta(days=14)).date()
    assert finnhub.asked == [("ANT", (first + timedelta(days=n)).isoformat()) for n in range(15)]
    titles = {item.title for item in store.query("ANT", before=LATER)}
    assert "ANT headline from Yahoo" in titles and f"ANT on {first}" in titles
    assert (tmp_path / "raw" / "finnhub" / "2026-12-02.jsonl").exists()
    assert (tmp_path / "raw" / "yfinance" / "2026-12-02.jsonl").exists()


def test_the_window_follows_the_config(store, tmp_path):
    finnhub = Finnhub()
    run(store, tmp_path, "ANT", finnhub, lookback_days=3)
    assert [day for _, day in finnhub.asked] == [
        "2026-11-29", "2026-11-30", "2026-12-01", "2026-12-02",
    ]  # fmt: skip


def test_a_collected_ticker_with_yahoo_working_does_not_ask_finnhub(store, tmp_path):
    collection(tmp_path, hours_old=24)
    finnhub = Finnhub()
    assert run(store, tmp_path, "NVDA", finnhub) == []
    assert finnhub.asked == []


def test_without_a_collection_a_studied_ticker_is_fetched_as_any_other(store, tmp_path):
    finnhub = Finnhub()
    assert run(store, tmp_path, "NVDA", finnhub) == []
    assert len(finnhub.asked) == 15


def test_a_collection_more_than_a_day_old_is_not_relied_on(store, tmp_path):
    collection(tmp_path, hours_old=24.1)
    finnhub = Finnhub()
    run(store, tmp_path, "NVDA", finnhub)
    assert len(finnhub.asked) == 15


def test_a_recent_yahoo_archive_does_not_stand_in_for_finnhub_s(store, tmp_path):
    collection(tmp_path, hours_old=1, source="yfinance")
    finnhub = Finnhub()
    run(store, tmp_path, "NVDA", finnhub)
    assert len(finnhub.asked) == 15


def test_a_ticker_outside_the_collection_is_fetched_however_recent_it_is(store, tmp_path):
    collection(tmp_path, hours_old=1)
    finnhub = Finnhub()
    run(store, tmp_path, "ANT", finnhub)
    assert len(finnhub.asked) == 15


def test_a_collected_ticker_asks_finnhub_when_yahoo_fails(store, tmp_path):
    collection(tmp_path, hours_old=1)
    finnhub = Finnhub()
    reasons = run(store, tmp_path, "NVDA", finnhub, yahoo=yahoo_down)
    assert reasons == [
        "live collection failed: RuntimeError: *** YAHOO! FINANCE IS CURRENTLY DOWN! ***"
    ]
    assert len(finnhub.asked) == 15
    assert len(store.query("NVDA", before=LATER)) == 15


def test_no_finnhub_key_is_said_and_the_run_goes_on(store, tmp_path):
    assert run(store, tmp_path, "ANT", None) == ["Finnhub not fetched: FINNHUB_API_KEY not set"]
    assert len(store.query("ANT", before=LATER)) == 1  # Yahoo's item


def test_no_key_matters_only_when_finnhub_is_needed(store, tmp_path):
    collection(tmp_path, hours_old=1)
    assert run(store, tmp_path, "NVDA", None) == []


def test_a_finnhub_failure_is_said_with_yahoo_s(store, tmp_path):
    reasons = run(store, tmp_path, "ANT", Finnhub(FinnhubError("HTTP 429")), yahoo=yahoo_down)
    assert reasons == [
        "live collection failed: RuntimeError: *** YAHOO! FINANCE IS CURRENTLY DOWN! ***",
        "live Finnhub collection failed: FinnhubError: HTTP 429",
    ]

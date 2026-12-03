"""The MCP server's checks and answers, without the `mcp` package (docs/specs/17)."""

import hashlib
import json
import socket
from datetime import UTC, date, datetime, timedelta

import pytest

from sluice import mcp_server
from sluice.agents import tools
from sluice.agents.config import load_config
from sluice.fundamentals.store import FundamentalsStore
from sluice.mcp_server import TOOLS, Paths, Refused, answer, parse_as_of, parse_ticker, tool_list
from sluice.news.models import NewsItem
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from tests.agents.test_pipeline import CLOSE, DAY, article
from tests.fundamentals.statements import stock
from tests.prices.series import series

V3 = load_config("v3")
NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)
AS_OF = CLOSE.isoformat()  # 2026-09-30 16:00 Eastern
LATER = date(2026, 10, 9)  # prices are stored past the decision day
UPDATED = datetime(2026, 10, 10, 12, 0, tzinfo=UTC)  # when the news store was last collected


def copy(n: int, published: datetime, title: str) -> NewsItem:
    """Another copy of a story from the same vendor: a reprint once published."""
    return article(n, published, title).model_copy(update={"url": f"https://example.org/{n}"})


def make_stores(tmp_path) -> Paths:
    """Stores with news on both sides of AS_OF and prices past it, for the server to read."""
    paths = Paths(tmp_path / "news.db", tmp_path / "prices.db", tmp_path / "statements")
    with NewsStore(paths.news) as news, PriceStore(paths.prices) as prices:
        news.add(
            [
                article(1, CLOSE - timedelta(days=2), "Export controls hit chip sales"),
                article(2, CLOSE - timedelta(seconds=1), "Chipmaker beats on revenue"),
                article(3, CLOSE, "Chip news published at the close"),
                article(4, CLOSE + timedelta(hours=1), "Chip news published after the close"),
                article(5, CLOSE - timedelta(days=20), "Chip news older than the lookback"),
                copy(6, CLOSE + timedelta(hours=2), "Chipmaker beats on revenue"),
                article(7, UPDATED - timedelta(minutes=5), "Chip news collected last"),
            ]
        )
        news.rebuild_clusters()
        prices.replace("NVDA", series(LATER, 270, drift=0.002))
        prices.replace("SPY", series(LATER, 270, drift=0.001))
    stock(FundamentalsStore(paths.statements), "NVDA")
    return paths


@pytest.fixture
def paths(tmp_path):
    return make_stores(tmp_path)


def ask(paths, name, **arguments):
    return answer(name, {"ticker": "NVDA", "as_of": AS_OF, **arguments}, NOW, paths)


def pipeline(paths, name, ticker="NVDA", when=CLOSE, **arguments):
    """The same call through the pipeline's tool layer."""
    with (
        NewsStore(paths.news) as news,
        PriceStore(paths.prices) as prices,
    ):
        ctx = tools.ToolContext(ticker, when, news, prices, FundamentalsStore(paths.statements), V3)
        return tools.call(ctx, name, json.dumps(arguments))


# --- the tools offered ---


def test_the_four_v3_tools_are_offered_with_a_required_ticker_and_as_of():
    offered = tool_list()
    assert [t["name"] for t in offered] == list(TOOLS)
    for tool, spec in zip(offered, tools.specs(V3, list(TOOLS)), strict=True):
        schema = tool["input_schema"]
        assert schema["required"] == ["ticker", "as_of"]
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == {"ticker", "as_of", *spec.parameters["properties"]}
        assert "default" not in schema["properties"]["as_of"]
        assert "default" not in schema["properties"]["ticker"]
        assert tool["description"].startswith(spec.description)
    assert "get_patterns" not in {t["name"] for t in offered}


# --- checks before anything is read ---


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        (None, "as_of is required"),
        (20260930, "must be a string"),
        ("last Tuesday", "not an ISO 8601 time"),
        ("2026-09-30", "no UTC offset"),
        ("2026-09-30T16:00:00", "no UTC offset"),
        ("2026-12-04T12:00:01Z", "later than now"),
        ("2026-12-04T08:00:01-04:00", "later than now"),
    ],
)
def test_a_bad_as_of_is_refused(value, problem):
    with pytest.raises(Refused, match=problem):
        parse_as_of(value, NOW)


def test_as_of_is_taken_in_utc():
    assert parse_as_of("2026-09-30T16:00:00-04:00", NOW) == CLOSE
    assert parse_as_of("2026-09-30T20:00:00Z", NOW) == CLOSE
    assert parse_as_of(NOW.isoformat(), NOW) == NOW  # now itself is allowed


@pytest.mark.parametrize("value", [None, "", "nvda; drop", "1NVDA", "TOOLONGTICKER", 7])
def test_a_bad_ticker_is_refused(value):
    with pytest.raises(Refused):
        parse_ticker(value)


def test_a_ticker_is_read_as_the_pipeline_reads_it():
    assert parse_ticker(" nvda ") == "NVDA"
    assert parse_ticker("GOOG") == "GOOGL"
    assert parse_ticker("BRK.B") == "BRK.B"


@pytest.mark.parametrize(
    "arguments",
    [
        {"ticker": "NVDA"},
        {"ticker": "NVDA", "as_of": "2026-09-30"},
        {"ticker": "NVDA", "as_of": "2027-01-01T00:00:00Z"},
        {"as_of": AS_OF},
        {"ticker": "", "as_of": AS_OF},
    ],
)
def test_a_refused_call_reads_no_store(monkeypatch, tmp_path, arguments):
    def opened(*args, **kwargs):
        raise AssertionError("a store was opened")

    monkeypatch.setattr(mcp_server, "NewsStore", opened)
    monkeypatch.setattr(mcp_server, "PriceStore", opened)
    got = answer("search_news", arguments, NOW, Paths(tmp_path / "n.db", tmp_path / "p.db"))
    assert got.is_error and got.text.startswith("Error:")


def test_an_unknown_tool_or_argument_is_refused_and_gives_no_data(paths):
    for name, extra in [
        ("get_patterns", {}),
        ("search_news", {"date": "2026-10-08"}),
        ("search_news", {"decision_time": "2026-10-08T00:00:00Z"}),
        ("get_price_history", {"before": "2026-10-08"}),
    ]:
        got = ask(paths, name, **extra)
        assert got.is_error and got.text.startswith("Error:")
        assert "[N" not in got.text and "[P:" not in got.text


# --- point in time, tool by tool ---


def test_search_news_gives_nothing_published_from_as_of_on(paths):
    got = ask(paths, "search_news", query="chip news close collected revenue", days=99, limit=99)
    assert not got.is_error
    for late in ("at the close", "after the close", "collected last"):
        assert late not in got.text
    # the copy published after as_of is not counted as a reprint
    revenue = next(line for line in got.text.splitlines() if "beats on revenue" in line)
    assert "reprints" not in revenue
    assert "reprints: 1" in pipeline(paths, "search_news", when=UPDATED).content


def test_price_tools_stop_at_the_last_session_closed_by_as_of(paths):
    midday = "2026-09-30T12:00:00-04:00"  # the session of DAY is still open
    before = DAY - timedelta(days=1)
    history = answer(
        "get_price_history", {"ticker": "NVDA", "as_of": midday, "days": 250}, NOW, paths
    )
    assert f"P:day_{before:%Y%m%d}" in history.text
    assert f"P:day_{DAY:%Y%m%d}" not in history.text and "2026-10-" not in history.text
    indicators = answer("get_indicators", {"ticker": "NVDA", "as_of": midday}, NOW, paths)
    assert f"Indicators as of the close of {before}:" in indicators.text


def test_fundamentals_give_no_quarter_unpublished_by_as_of(paths):
    # 2026-06-30 counts as published 60 days on, on 2026-08-29
    early = answer(
        "get_fundamentals", {"ticker": "NVDA", "as_of": "2026-08-28T20:00:00Z"}, NOW, paths
    )
    assert not early.is_error and "2026-03-31" in early.text and "2026-06-30" not in early.text
    late = answer(
        "get_fundamentals", {"ticker": "NVDA", "as_of": "2026-08-29T20:00:00Z"}, NOW, paths
    )
    assert "2026-06-30" in late.text


# --- the same text as the pipeline ---


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_indicators", {}),
        ("get_price_history", {"days": 30}),
        ("search_news", {"query": "chip revenue"}),
        ("search_news", {}),
        ("get_fundamentals", {"quarters": 2}),
    ],
)
def test_a_call_gives_the_pipelines_text_word_for_word(paths, name, arguments):
    got = ask(paths, name, **arguments)
    assert not got.is_error
    assert got.text == pipeline(paths, name, **arguments).content


def test_limits_are_cut_and_said_as_in_the_pipeline(paths):
    got = ask(paths, "search_news", days=60, limit=99)
    assert "Note: days 60 is above the limit; 14 was used." in got.text
    assert "Note: limit 99 is above the limit; 20 was used." in got.text
    assert got.text == pipeline(paths, "search_news", days=60, limit=99).content


# --- server notes ---


def test_a_ticker_outside_the_universe_is_answered_with_a_note(paths):
    got = answer("search_news", {"ticker": "ANT", "as_of": AS_OF}, NOW, paths)
    assert not got.is_error
    assert got.text.startswith(pipeline(paths, "search_news", ticker="ANT").content)
    assert got.text.splitlines()[-1].startswith(
        "Server note: ANT is outside the research universe; Sluice has no backtest evidence"
    )


def test_an_as_of_past_what_the_stores_hold_is_noted(paths):
    late = "2026-11-20T21:30:00Z"  # after the close
    news = answer("search_news", {"ticker": "NVDA", "as_of": late}, NOW, paths)
    assert news.text.splitlines()[-1] == (
        "Server note: the news store was last updated at 2026-10-10 08:00 ET; anything "
        "published after that is not in it."
    )
    prices = answer("get_price_history", {"ticker": "NVDA", "as_of": late}, NOW, paths)
    assert prices.text.splitlines()[-1] == (
        f"Server note: the price store's daily bars for NVDA end on {LATER}; the last session "
        "closed by as_of was 2026-11-20."
    )
    for name in TOOLS:  # nothing is noted while the stores reach as_of
        assert "Server note" not in ask(paths, name).text


# --- read only, offline ---


def _digest(paths) -> dict[str, str]:
    files = [paths.news, paths.prices, *sorted(paths.statements.rglob("*"))]
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}


def test_calls_use_no_network_and_change_no_file(monkeypatch, paths):
    def no_network(*args, **kwargs):
        raise AssertionError("the network was used")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    before = _digest(paths)
    for name in TOOLS:
        for ticker in ("NVDA", "ANT"):
            got = answer(name, {"ticker": ticker, "as_of": AS_OF}, NOW, paths)
            assert not got.is_error, got.text
    assert _digest(paths) == before


def test_a_missing_store_is_an_error_and_is_not_created(tmp_path):
    paths = Paths(tmp_path / "news.db", tmp_path / "prices.db", tmp_path / "statements")
    got = answer("search_news", {"ticker": "NVDA", "as_of": AS_OF}, NOW, paths)
    assert got.is_error and "cannot be read" in got.text
    assert list(tmp_path.iterdir()) == []

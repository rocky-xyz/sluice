import json
from datetime import UTC, datetime

import pytest

from sluice.news.finnhub import archive, import_archive, parse_item
from sluice.news.finnhub_links import LINKS, load_links
from sluice.news.publishers import publisher_for
from sluice.news.store import NewsStore

FETCHED = datetime(2026, 10, 13, 12, 0, tzinfo=UTC)
LATER = datetime(2027, 1, 1, tzinfo=UTC)
FOOL = "https://www.fool.com/investing/2026/01/09/prediction/"
YAHOO = "https://finance.yahoo.com/news/nvidia-ceo-213108932.html"


def item(n: int, source: str = "Yahoo", **overrides) -> dict:
    raw = {
        "datetime": 1768173623,  # 2026-01-11
        "headline": f"Headline {n}",
        "id": n,
        "source": source,
        "summary": "Summary.",
        "url": f"https://finnhub.io/api/news?id={n}",
    }
    raw.update(overrides)
    return raw


def followed(raw_dir, links: dict[int, str | None]) -> None:
    """Links as `sluice news resolve-links` recorded them at `research-final`."""
    path = raw_dir / LINKS / "2026-01-11.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        json.dumps({"id": n, "status": 302 if to else 404, "location": to, "at": "2026-10-13"}) + "\n"
        for n, to in links.items()
    ))  # fmt: skip


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (FOOL, "Motley Fool"),
        ("https://247wallst.com/investing/2026/01/09/x/", "24/7 Wall St."),
        ("https://investorshub.advfn.com/a/1", "InvestorsHub"),
        ("https://app.moby.co/a/1", "Moby"),
        ("https://news.example.org/a/1", "news.example.org"),
        ("https://www.Axios.com/2026/01/09/x", "axios.com"),
        (YAHOO, None),
        ("https://sg.finance.yahoo.com/news/x.html", None),
        ("https://notyahoo.com/x", "notyahoo.com"),
        (None, None),
        ("", None),
    ],
)
def test_publisher_is_read_from_the_host(url, expected):
    assert publisher_for(url) == expected


def test_aggregated_item_takes_its_publisher_from_where_its_link_leads():
    assert parse_item(item(1), "NVDA", FETCHED).publisher is None
    assert parse_item(item(1), "NVDA", FETCHED, YAHOO).publisher is None
    resolved = parse_item(item(1), "NVDA", FETCHED, FOOL)
    assert resolved.publisher == "Motley Fool"
    assert resolved.url == "https://finnhub.io/api/news?id=1"  # the stored identity does not move
    assert parse_item(item(1, "Benzinga"), "NVDA", FETCHED, FOOL).publisher == "Benzinga"


def test_the_recorded_links_are_read_back(tmp_path):
    assert load_links(tmp_path) == {}
    followed(tmp_path, {1: FOOL, 2: None})
    assert load_links(tmp_path) == {1: FOOL, 2: None}


def test_import_fills_in_publishers_once_links_are_followed(tmp_path):
    raw_dir = tmp_path / "raw"
    archive(raw_dir, "NVDA", FETCHED, [item(1), item(2)])
    with NewsStore(tmp_path / "news.db") as store:
        import_archive(raw_dir, store)
        assert {r.publisher for r in store.query("NVDA", before=LATER)} == {None}

        followed(raw_dir, {1: FOOL, 2: YAHOO})
        again = import_archive(raw_dir, store)
        assert (again.inserted, again.skipped) == (0, 2)  # same articles, no duplicates
        rows = {r.title: r.publisher for r in store.query("NVDA", before=LATER)}
        assert rows == {"Headline 1": "Motley Fool", "Headline 2": None}

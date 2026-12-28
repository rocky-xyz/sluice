import json
from datetime import UTC, datetime

from sluice.news import finnhub
from sluice.news.store import NewsStore
from sluice.news.yahoo_publishers import LOG_DIR, load_publishers

NOW = datetime(2026, 10, 18, 12, 0, tzinfo=UTC)
LATER = datetime(2027, 1, 1, tzinfo=UTC)


def attempted(raw_dir, providers: dict[int, str | None]) -> None:
    """Attempts as `sluice news resolve-publishers` logged them at `research-final`, by Finnhub url."""
    path = raw_dir / LOG_DIR / "2026-10-18.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(
        json.dumps({"url": f"https://finnhub.io/api/news?id={n}", "status": 200, "provider": p})
        + "\n"
        for n, p in providers.items()
    ))  # fmt: skip


def test_the_logged_attempts_are_read_back_by_url(tmp_path):
    assert load_publishers(tmp_path) == {}
    attempted(tmp_path, {1: "Benzinga", 2: None})
    assert load_publishers(tmp_path) == {
        "https://finnhub.io/api/news?id=1": "Benzinga",
        "https://finnhub.io/api/news?id=2": None,
    }


def test_a_store_rebuilt_from_the_archive_gets_its_publishers_back(tmp_path):
    raw_dir = tmp_path / "raw"
    raws = [_raw(1), _raw(2), _raw(3, source="Reuters")]
    finnhub.archive(raw_dir, "NVDA", NOW, raws)
    attempted(raw_dir, {1: "Benzinga", 2: None})

    with NewsStore(tmp_path / "rebuilt.db") as store:
        finnhub.import_archive(raw_dir, store)
        rows = {r.title: r.publisher for r in store.query("NVDA", before=LATER)}
        assert rows == {"Headline 1": "Benzinga", "Headline 2": None, "Headline 3": "Reuters"}


def test_a_page_publisher_never_overrides_a_known_one():
    raw = _raw(1, source="Reuters")
    assert finnhub.parse_item(raw, "NVDA", NOW, page_publisher="Benzinga").publisher == "Reuters"
    linked = finnhub.parse_item(
        _raw(1), "NVDA", NOW, "https://www.fool.com/a/", page_publisher="Benzinga"
    )
    assert linked.publisher == "Motley Fool"


def _raw(n: int, source: str = "Yahoo") -> dict:
    return {
        "datetime": int(NOW.timestamp()) - 3600,
        "headline": f"Headline {n}",
        "id": n,
        "source": source,
        "summary": "Summary.",
        "url": f"https://finnhub.io/api/news?id={n}",
    }

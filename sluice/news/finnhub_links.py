"""Where Finnhub's article links lead, as recorded at `research-final` by `sluice news resolve-links`.

Finnhub gives a redirect, not the article's address. The links followed so far
are kept in the raw archive; `finnhub.import_archive` applies them again to a
store rebuilt from it. This branch only reads that record (docs/specs/14).
"""

from pathlib import Path

from sluice.news.archive import archive_files, read_records

LINKS = "finnhub_links"


def load_links(raw_dir: Path) -> dict[int, str | None]:
    """Article id -> redirect target (None for a dead link), for every link followed so far."""
    return {
        record["id"]: record["location"]
        for path in archive_files(raw_dir, LINKS)
        for record in read_records(path)
    }

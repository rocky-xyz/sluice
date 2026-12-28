"""Publishers read from Yahoo-hosted pages, as recorded at `research-final` by `sluice news resolve-publishers`.

Finnhub's "source" for many Yahoo-hosted articles is just the aggregator, not
the original publisher; the page names the true one. Every attempt was logged
by the article's url -- the Finnhub redirect, which stays the same across
rebuilds -- so `finnhub.import_archive` can apply the finds to a store rebuilt
from the raw archive. This branch only reads that log (docs/specs/14).
"""

from pathlib import Path

from sluice.news.archive import archive_files, read_records

LOG_DIR = "yahoo_publishers"


def load_publishers(raw_dir: Path) -> dict[str, str | None]:
    """Url -> publisher read from its page (None when none was found), for every attempt so far."""
    return {
        record["url"]: record["provider"]
        for path in archive_files(raw_dir, LOG_DIR)
        for record in read_records(path)
    }

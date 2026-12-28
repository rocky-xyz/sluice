"""News collected for one ticker at the start of a decision made now (docs/specs/15, task 16.1).

Yahoo is always asked. Finnhub is asked too for a ticker the scheduled
collection in `data/` does not cover, which otherwise has only Yahoo's few
latest items, and for any ticker when Yahoo fails. Finnhub is asked day by day
over the news window the analysts search, today included.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sluice import paths
from sluice.news import finnhub, yahoo
from sluice.news.store import NewsStore
from sluice.universe import UNIVERSE, canonical

RAW = paths.LOCAL_RAW  # live items are archived apart from the collection repository
WAITS = (30.0,)  # after an HTTP 429: one wait, then give up; a person is waiting


def collect(
    ticker: str,
    decision_time: datetime,
    lookback_days: int,
    store: NewsStore,
    finnhub_fetch: finnhub.Fetch | None,
    yahoo_fetch: Callable[[str], list[dict]] = yahoo.fetch_raw,
    raw_dir: Path = RAW,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> list[str]:
    """Collect into `store`; what could not be collected, one reason per source.

    `finnhub_fetch` is None when there is no Finnhub key.
    """
    symbol = canonical(ticker)
    reasons = []
    error = yahoo.collect([symbol], store, raw_dir=raw_dir, fetch=yahoo_fetch, now=now)[0].error
    if error:
        reasons.append(f"live collection failed: {error}")
    if symbol in UNIVERSE and not error:
        return reasons  # the scheduled collection has its Finnhub news
    if finnhub_fetch is None:
        reasons.append("Finnhub not fetched: FINNHUB_API_KEY not set")
        return reasons
    since = (decision_time - timedelta(days=lookback_days)).astimezone(UTC).date()
    result = finnhub.collect([symbol], store, finnhub_fetch, raw_dir, now=now, since=since)[0]
    if result.error:
        reasons.append(f"live Finnhub collection failed: {result.error}")
    return reasons

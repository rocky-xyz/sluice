"""News collected for one ticker at the start of a decision made now (docs/specs/15, 19).

Yahoo is always asked. Finnhub is asked too, or a ticker would have only
Yahoo's few latest items, unless the scheduled collection has it already: the
ticker is one it covers, and its Finnhub archive is there and at most a day
old. When Yahoo fails, Finnhub is asked for any ticker. It is asked day by day
over the news window the analysts search, today included.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from sluice import paths
from sluice.news import finnhub, yahoo
from sluice.news.freshness import MAX_AGE, newest_collected
from sluice.news.store import NewsStore
from sluice.universe import UNIVERSE, canonical

RAW = paths.LOCAL_RAW  # live items are archived apart from the collection repository
WAITS = (30.0,)  # after an HTTP 429: one wait, then give up; a person is waiting


def collection_covers(symbol: str, decision_time: datetime, collected: Path) -> bool:
    """Whether the scheduled collection has `symbol`'s Finnhub news up to the last day."""
    if symbol not in UNIVERSE:
        return False
    newest = newest_collected(collected, (finnhub.SOURCE,)).get(finnhub.SOURCE)
    return newest is not None and decision_time - newest <= MAX_AGE


def collect(
    ticker: str,
    decision_time: datetime,
    lookback_days: int,
    store: NewsStore,
    finnhub_fetch: finnhub.Fetch | None,
    yahoo_fetch: Callable[[str], list[dict]] = yahoo.fetch_raw,
    raw_dir: Path = RAW,
    collected: Path = paths.COLLECTED,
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
    if not error and collection_covers(symbol, decision_time, collected):
        return reasons
    if finnhub_fetch is None:
        reasons.append("Finnhub not fetched: FINNHUB_API_KEY not set")
        return reasons
    since = (decision_time - timedelta(days=lookback_days)).astimezone(UTC).date()
    result = finnhub.collect([symbol], store, finnhub_fetch, raw_dir, now=now, since=since)[0]
    if result.error:
        reasons.append(f"live Finnhub collection failed: {result.error}")
    return reasons

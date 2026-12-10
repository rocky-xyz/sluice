"""What a council run needs besides its config: the stores, the cached LLM, the live fetchers.

Both the interactive run and the batch (docs/specs/18) build them here, so the
two send the models the same requests. The live fetchers run one at a time:
the news store takes no lock of its own, and the vendors limit how often they
may be asked. A single interactive run never waits on them.
"""

import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import ParamSpec, TypeVar

from sluice.agents.cache import CallCache
from sluice.agents.config import PipelineConfig
from sluice.agents.events import OnEvent
from sluice.agents.graph import Deps
from sluice.agents.llm import CachedLLM, Completer
from sluice.fundamentals import alphavantage
from sluice.fundamentals import store as statements_store
from sluice.fundamentals.store import FundamentalsStore
from sluice.news import finnhub, live
from sluice.news.store import NewsStore
from sluice.prices.store import PriceStore
from sluice.prices.yahoo import fetch_bars

P = ParamSpec("P")
R = TypeVar("R")


def one_at_a_time(call: Callable[P, R]) -> Callable[P, R]:
    """`call`, waiting for any other thread inside it to finish first."""
    lock = threading.Lock()

    def guarded(*args: P.args, **kwargs: P.kwargs) -> R:
        with lock:
            return call(*args, **kwargs)

    return guarded


@contextmanager
def session_deps(
    config: PipelineConfig, client: Completer, on_event: OnEvent | None
) -> Iterator[Deps]:
    """The stores, the cached LLM and the live fetchers a session run needs, as `Deps`."""
    statements = FundamentalsStore()
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    news_client = finnhub.Client(finnhub_key, waits=live.WAITS) if finnhub_key else None
    with (
        NewsStore(Path("data/news.db")) as store,
        PriceStore(fetch=fetch_bars) as prices,
        CallCache() as cache,
    ):

        def collect_news(symbol: str, decision_time: datetime) -> list[str]:
            fetch = news_client.company_news if news_client else None
            return live.collect(symbol, decision_time, config.news.lookback_days, store, fetch)

        def fetch_statements(symbol: str) -> str | None:
            vendor_key = os.environ.get("ALPHA_VANTAGE_API_KEY", "").strip()
            if not vendor_key:
                return "ALPHA_VANTAGE_API_KEY is not set"
            result = statements_store.fetch([symbol], alphavantage.Client(vendor_key), statements)
            return result.stopped or next(iter(result.failed), None)

        llm = CachedLLM(cache, client, on_event=on_event)
        yield Deps(
            store, prices, statements, llm, config,
            one_at_a_time(collect_news), one_at_a_time(fetch_statements),
            on_event=on_event,
        )  # fmt: skip

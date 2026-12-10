"""What the analysts' tools read from the stores, cut at the decision time (docs/specs/08)."""

from datetime import date, datetime

from sluice.agents import fundamentals, indicators
from sluice.agents.config import FundamentalsConfig, PricesConfig
from sluice.agents.state import (
    FundamentalInput,
    Gap,
    NewsInput,
    PriceInput,
)
from sluice.fundamentals.store import FundamentalsStore
from sluice.market_calendar import last_closed_session
from sluice.news.models import StoredNews
from sluice.news.timeutil import ET
from sluice.prices.store import PriceStore
from sluice.universe import canonical

VALUE_DIGITS = 4  # indicators are rounded so that float noise cannot change a prompt


def prefetch_prices(
    prices: PriceStore, ticker: str, decision_time: datetime, config: PricesConfig
) -> tuple[list[PriceInput], date | None, list[Gap]]:
    """Indicators on the last trading day that had closed by the decision time.

    A day's bar counts only once its session is over, so a backtest at the close
    of T uses T's bar and nothing later, and a run during trading hours uses the
    previous day's.
    """
    through = last_closed_session(decision_time)
    bars = prices.history(ticker, through, config.lookback_days)
    if not bars:
        return [], None, [Gap(kind="prices", reason="no price history")]

    gaps = []
    as_of = bars[-1].day
    if as_of < through:
        reason = f"prices end on {as_of}, before the last closed session {through}"
        gaps.append(Gap(kind="prices", reason=reason))
    benchmark = canonical(config.benchmark)
    reference = (
        None  # the benchmark has no excess return over itself
        if canonical(ticker) == benchmark
        else prices.history(benchmark, as_of, config.lookback_days)
    )
    chosen = config.selected_indicators
    values = indicators.compute(bars, reference, chosen)
    expected = [name for name in chosen if reference is not None or not name.startswith("excess_")]
    if missing := [name for name in expected if name not in values]:
        gaps.append(Gap(kind="prices", reason=f"could not compute: {', '.join(missing)}"))
    shown = [
        PriceInput(ref=f"P:{name}", name=name, value=round(values[name], VALUE_DIGITS))
        for name in chosen
        if name in values
    ]
    return shown, as_of, gaps


def select_news(items: list[StoredNews], max_items: int) -> list[StoredNews]:
    """At most `max_items`: the most reprinted, then the most recent. Returned oldest first."""
    ranked = sorted(items, key=lambda item: (item.reprint_count, item.published_at), reverse=True)
    return sorted(ranked[:max_items], key=lambda item: (item.published_at, item.id))


def _news_input(item: StoredNews) -> NewsInput:
    return NewsInput(
        ref=f"N{item.id}",
        title=item.title,
        summary=item.summary,
        publisher=item.publisher,
        published_at=item.published_at,
        session=item.session,
        reprint_count=item.reprint_count,
    )


def prefetch_fundamentals(
    statements: FundamentalsStore,
    prices: PriceStore,
    ticker: str,
    decision_time: datetime,
    config: FundamentalsConfig,
) -> tuple[list[FundamentalInput], list[Gap]]:
    """Figures from the quarters that count as published on the decision day.

    Statements are only read from the store, never fetched here: the vendor's
    daily quota is too small to spend without being asked.
    """

    def gap(reason: str) -> Gap:
        return Gap(kind="fundamentals", reason=reason)

    stored = statements.quarters(ticker)
    if stored is None:
        return [], [gap("no statements stored for this ticker")]
    decision_day = decision_time.astimezone(ET).date()
    seen = fundamentals.visible(stored, decision_day, config.lag_days)
    if not seen:
        return [], [gap("no quarter counts as published yet")]

    last_bar = prices.history(ticker, last_closed_session(decision_time), limit=1)
    close = last_bar[0].raw_close if last_bar else None
    figures = fundamentals.compute(seen, close, config.quarters)
    units = dict(fundamentals.QUARTER_FIGURES)
    shown = []
    for name in fundamentals.names(config.quarters):
        if name not in figures:
            continue
        value, quarter = figures[name]
        unit = units.get(name.rsplit("_q", 1)[0], "multiple")
        shown.append(
            FundamentalInput(
                ref=f"F:{name}",
                name=name,
                value=value if unit == "amount" else round(value, VALUE_DIGITS),
                unit=unit,
                currency=quarter.currency if unit == "amount" else None,
                quarter_end=quarter.end,
                visible_from=fundamentals.visible_from(quarter, config.lag_days),
            )
        )

    gaps = []
    if len(seen) < config.quarters:
        gaps.append(gap(f"only {len(seen)} of {config.quarters} quarters are published"))
    gapped = fundamentals.after_gaps(seen)
    for quarter in reversed(seen[-config.quarters :]):  # newest first, as the figures are named
        if quarter.end in gapped:
            gaps.append(
                gap(
                    f"the quarter ending {quarter.end} follows missing quarters (the one before "
                    f"ends {gapped[quarter.end]}) and may cover more than one quarter: "
                    "no year-on-year figures for it"
                )
            )
    currencies = {quarter.currency for quarter in seen[-4:]}
    if currencies != {fundamentals.PRICE_CURRENCY}:
        gaps.append(gap(f"no valuation: statements are in {', '.join(sorted(currencies))}"))
    if missing := [n for n in fundamentals.names(config.quarters) if n not in figures]:
        gaps.append(gap(f"could not compute: {', '.join(missing)}"))
    return shown, gaps

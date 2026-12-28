"""`sluice council run`: the council on several tickers at one decision time (docs/specs/18).

The forward test needs runs that are many, regular and comparable. A batch
decides every ticker as of the same moment, after the US close, on fresh news
and current statements; it checks all that before any model is asked, and a
ticker that fails leaves the others alone. Each run is the interactive one,
saved and archived the same way. Only a batch run with `--scheduled` counts for
the forward test (docs/specs/20): the archive keeps that with each run.
"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path

from langgraph.graph.state import CompiledStateGraph
from rich.console import Console

from sluice.agents import council_archive
from sluice.agents.config import CouncilConfig
from sluice.agents.council import run_council
from sluice.agents.council_state import CouncilState
from sluice.costs import Tally, list_price, spend
from sluice.fundamentals.store import FundamentalsStore
from sluice.market_calendar import close_of, session_of
from sluice.news.freshness import Freshness
from sluice.news.timeutil import ET
from sluice.session import flow
from sluice.session.report import SESSIONS, save_council
from sluice.universe import canonical

# A quarter is reported within about 92 days of its end; 60 more allow for the vendor.
# Past both with nothing newer stored, a newer quarter is surely out: fetch it first.
STALE_AFTER = timedelta(days=92 + 60)
QUOTA = "each ticker takes 3 of Alpha Vantage's 25 calls a day"


# --- before any model is asked ---


@dataclass
class Preflight:
    tickers: list[str]  # canonical, each once, in the order given
    problems: list[str] = field(default_factory=list)  # any of them: nothing runs
    notes: list[str] = field(default_factory=list)  # worth saying, not in the way


def unique_tickers(text: str) -> list[str]:
    return list(dict.fromkeys(canonical(t) for t in text.split(",") if t.strip()))


def stale_statements(ticker: str, today: date, statements: FundamentalsStore) -> date | None:
    """The latest stored quarter's end when a newer quarter should be out by `today`.

    None when the statements are current, or when there are none at all: those
    the run fetches itself, as an interactive run does.
    """
    quarters = statements.quarters(ticker)
    if not quarters:
        return None
    end = quarters[-1].end
    return end if end + STALE_AFTER <= today else None


def market_open(now: datetime) -> str | None:
    """Why a batch cannot start during the New York session, or None after the close."""
    if session_of(now) != "regular":
        return None
    closes = close_of(now.astimezone(ET).date())
    return (
        f"The New York session is open until {closes.astimezone(ET):%H:%M} ET "
        f"({closes:%H:%M} UTC): run after the close, so prices and news end at the same day."
    )


def news_problems(
    news: Callable[[], Freshness], import_news: Callable[[], str], confirmed: bool
) -> tuple[list[str], list[str]]:
    """(problems, notes) about the news store; collected news is imported first when confirmed."""
    notes: list[str] = []
    state = news()
    if state.unimported and confirmed:
        try:
            notes.append(import_news())
        except Exception as exc:  # noqa: BLE001 - the store is as it was; the check says the rest
            return [f"Importing the collected news failed: {exc}"], notes
        state = news()
    elif state.unimported:
        notes.append(f"With --yes, {' and '.join(state.unimported)} news is imported first.")
        state = replace(state, unimported=())
    return state.problems(), notes


def preflight(
    tickers: list[str],
    now: datetime,
    council: CouncilConfig,
    statements: FundamentalsStore,
    news: Callable[[], Freshness],
    import_news: Callable[[], str],
    history: Callable[[str], Callable[[CouncilConfig], str | None]],
    confirmed: bool,
) -> Preflight:
    """Every reason not to start, checked in order: the session, the news, each ticker.

    `history(ticker)` checks a ticker's prices as `flow.history_check` does.
    """
    check = Preflight(tickers)
    if not tickers:
        check.problems.append("No tickers given.")
        return check
    if reason := market_open(now):
        check.problems.append(reason)
        return check  # the rest would only be judged again after the close
    problems, notes = news_problems(news, import_news, confirmed)
    check.problems += problems
    check.notes += notes
    stale = []
    for ticker in tickers:
        if reason := flow.ticker_problem(ticker):
            check.problems.append(f"{ticker}: not {reason}.")
            continue
        if reason := flow.council_problem(ticker, council, history(ticker)):
            check.problems.append(f"{ticker}: {reason}.")
        if (end := stale_statements(ticker, now.date(), statements)) is not None:
            stale.append(ticker)
            check.problems.append(f"{ticker}: the latest stored quarter ends {end}.")
        if flow.outside_universe(ticker):
            check.notes.append(f"{ticker} is outside the research universe; it runs all the same.")
    if stale:
        check.problems.append(
            f"Fetch newer statements first: sluice fundamentals fetch --refresh "
            f"--tickers {','.join(stale)} ({QUOTA})."
        )
    return check


# --- the runs ---


@dataclass(frozen=True)
class Done:
    ticker: str
    state: CouncilState | None  # None when the run raised
    failure: str | None  # None when the chair gave a rating
    saved: Path | None
    archived: bool


@dataclass
class Batch:
    done: list[Done] = field(default_factory=list)
    not_run: list[str] = field(default_factory=list)  # cancelled by Ctrl-C before starting
    stopped: bool = False

    @property
    def failed(self) -> list[str]:
        return [d.ticker for d in self.done if d.failure is not None]


Run = Callable[[CompiledStateGraph, CouncilConfig, str, datetime], CouncilState]


def _finish(
    ticker: str, future: Future, council: CouncilConfig, origin: str, sessions: Path, archive: Path
) -> Done:
    """Save and archive a finished run, on the main thread: one writer for the archive."""
    try:
        state = future.result()
    except Exception as exc:  # noqa: BLE001 - one ticker's error must not stop the others
        return Done(ticker, None, f"{type(exc).__name__}: {exc}", None, False)
    saved = save_council(state, sessions)
    archived = council_archive.append(state, council, origin, archive)
    failure = None if state.get("chair") is not None else state["meta"].failure or "no rating"
    return Done(ticker, state, failure, saved, archived)


def line(done: Done, council: CouncilConfig) -> str:
    """One line per ticker: the rating and the pooled view, or why there is none."""
    if done.failure is not None:
        return f"{done.ticker:<6} failed: {done.failure}"
    state = done.state
    chair, pooled = state["chair"], state["aggregate"]
    p = pooled.probabilities
    cost = council_archive.record(state, council)["cost_usd"]
    return (
        f"{done.ticker:<6} {chair.rating} {chair.confidence:.2f} · "
        f"up {p['up']:.2f} base {p['base']:.2f} down {p['down']:.2f} · "
        f"dispersion {pooled.dispersion:.2f} ({pooled.level}) · ${cost:.3f}"
    )


def run_batch(
    graph: CompiledStateGraph,
    council: CouncilConfig,
    tickers: list[str],
    decision_time: datetime,
    console: Console,
    workers: int = 4,
    *,
    origin: str,
    sessions: Path = SESSIONS,
    archive: Path = council_archive.ARCHIVE,
    run: Run = run_council,
) -> Batch:
    """Every ticker decided as of `decision_time`, at most `workers` at once.

    Ctrl-C cancels the tickers not yet started; those running finish and are
    kept as any other. A second Ctrl-C stops at once.
    """
    batch = Batch()
    pool = ThreadPoolExecutor(max_workers=workers)
    futures = {pool.submit(run, graph, council, t, decision_time): t for t in tickers}
    handled: set[Future] = set()

    def finish(future: Future) -> None:
        handled.add(future)
        done = _finish(futures[future], future, council, origin, sessions, archive)
        batch.done.append(done)
        console.print(line(done, council), markup=False)

    try:
        for future in as_completed(futures):
            finish(future)
    except KeyboardInterrupt:
        batch.stopped = True
        cancelled = {f for f in futures if f not in handled and f.cancel()}
        batch.not_run = [futures[f] for f in futures if f in cancelled]
        running = [f for f in futures if f not in handled and f not in cancelled]
        if running:
            names = ", ".join(futures[f] for f in running)
            console.print(f"Stopping: waiting for {names} to finish (Ctrl-C again to quit).")
        for future in as_completed(running):
            finish(future)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return batch


# --- the end ---


def summary(
    batch: Batch, tally: Tally, started: datetime, ended: datetime, workers: int, origin: str
) -> list[str]:
    ok = len(batch.done) - len(batch.failed)
    lines = [f"{ok} rated, {len(batch.failed)} failed" + (
        f", {len(batch.not_run)} not run (stopped)" if batch.not_run else ""
    ) + "."]  # fmt: skip
    for model, usage in tally.snapshot().items():
        price = list_price(model)
        paid = "no price" if price is None else (
            f"${(usage.new_in * price[0] + usage.new_out * price[1]) / 1e6:.3f} at list price"
        )  # fmt: skip
        lines.append(
            f"  {model}: {usage.new_calls} new calls, {usage.cached_calls} from the cache, {paid}"
        )
    lines.append(f"Spent {spend(tally, started, ended).describe()}.")
    again = batch.failed + batch.not_run
    if again:
        scheduled = " --scheduled" if origin == council_archive.SCHEDULED else ""
        lines.append(f"Failed or not run: {', '.join(again)}. To run only those, at a new "
                     f"decision time: sluice council run --tickers {','.join(again)} "
                     f"--workers {workers}{scheduled} --yes")  # fmt: skip
    return lines

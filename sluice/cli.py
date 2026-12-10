from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from sluice import __version__
from sluice.universe import COMPANIES, UNIVERSE

DATA = "Data"  # the group of `sluice --help`
app = typer.Typer(
    help="Multi-agent equity research with a multi-model council. Run `sluice` alone in a "
    "terminal to analyse a stock now."
)
news_app = typer.Typer(help="News collection and storage.", no_args_is_help=True)
app.add_typer(news_app, name="news", rich_help_panel=DATA)
fundamentals_app = typer.Typer(help="Financial statements.", no_args_is_help=True)
app.add_typer(fundamentals_app, name="fundamentals", rich_help_panel=DATA)


def _version(value: bool) -> None:
    if value:
        typer.echo(f"sluice {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version and exit."
    ),
) -> None:
    load_dotenv()  # API keys live in a local .env; real environment variables win
    if ctx.invoked_subcommand is not None:
        return
    import sys

    if not (sys.stdin.isatty() and sys.stdout.isatty()):  # a pipe or CI: no questions
        typer.echo(ctx.get_help())
        raise typer.Exit()
    _session()


@contextmanager
def _weighting(config, cache, on_event=None) -> Iterator:
    """Scores, Jev and weight tables for a config that weights news; None when it does not.

    `on_event` hears every Jev answer (a cost tally)."""
    import os

    if not config.news.weighted:
        yield None
        return
    from sluice.agents.prefetch import Weighting
    from sluice.news.weight_tables import DEFAULT_ROOT, load_all
    from sluice.scoring.client import ENV_KEY, CachedJev, JevClient
    from sluice.scoring.config import load_scoring_config
    from sluice.scoring.store import ScoreStore

    key = os.environ.get(ENV_KEY, "").strip()
    if not key:
        reason = f"config {config.version} weights news"
        typer.echo(f"{ENV_KEY} is not set (put it in .env): {reason}.", err=True)
        raise typer.Exit(code=2)
    scoring = load_scoring_config(config.news.scoring_config)
    with ScoreStore() as scores:
        yield Weighting(
            scores=scores,
            tables=load_all(DEFAULT_ROOT, scoring.version),
            scoring=scoring,
            jev=CachedJev(cache, JevClient(key), on_event=on_event),
        )


def _session() -> None:
    """The welcome page, the questions, the live panel and the report (docs/specs/12, 14)."""
    import os
    from datetime import UTC, datetime

    from sluice.news import freshness
    from sluice.session import flow

    console = Console()
    flow.welcome(console)
    current = flow.load_current(os.environ)
    if isinstance(current, str):
        typer.echo(f"Cannot run the council: {current}.", err=True)
        raise typer.Exit(code=2)
    council, pipeline = current
    now = datetime.now(UTC)
    plan = flow.ask(
        console,
        now,
        council,
        pipeline,
        news=lambda: freshness.check(now),
        import_news=freshness.import_collected,
    )
    if plan is None:
        typer.echo("Nothing run.")
        raise typer.Exit(code=1)
    flow.save_last(plan)
    _run_council(plan, council, pipeline, console)


def _run_council(plan, council, pipeline, console: Console) -> None:
    """A multi-model council run (docs/specs/13): decided now, never a backtest."""
    import os
    from datetime import UTC, datetime

    from sluice.agents.config import council_run_id
    from sluice.agents.council import CouncilDeps, build_council_graph, run_council
    from sluice.agents.council_state import COUNCIL_STATE_MODELS
    from sluice.agents.graph import open_checkpointer
    from sluice.agents.llm import routed_client
    from sluice.costs import Tally
    from sluice.session import run as session
    from sluice.session.panel import Board, council_steps

    decision_time = datetime.now(UTC)
    title = (
        f"sluice · {plan.ticker} · ad hoc, {decision_time:%Y-%m-%d %H:%M} UTC · "
        f"council {council.version}-{council.digest}, not backtested"
    )
    live = session.fits(console)
    board = Board(title, pipeline, Tally(), steps=council_steps(council, pipeline))
    on_event = session.listener(board, console, live)
    checkpointer = open_checkpointer(models=COUNCIL_STATE_MODELS)
    try:
        with _session_deps(pipeline, routed_client(os.environ), on_event) as deps:
            graph = build_council_graph(CouncilDeps(deps, council), checkpointer)
            run_id = council_run_id(plan.ticker, decision_time, council)
            try:
                state = session.execute_run(
                    graph,
                    run_id,
                    lambda: run_council(graph, council, plan.ticker, decision_time),
                    board,
                    console,
                    live,
                )
            except KeyboardInterrupt:
                _stopped()
    finally:
        checkpointer.conn.close()
    if not session.finish_council(state, council, board, console):
        raise typer.Exit(code=1)


@contextmanager
def _session_deps(config, client, on_event) -> Iterator:
    """The stores, the cached LLM and the live fetchers a session run needs, as `Deps`."""
    import os
    from datetime import datetime

    from sluice.agents.cache import CallCache
    from sluice.agents.graph import Deps
    from sluice.agents.llm import CachedLLM
    from sluice.fundamentals import alphavantage
    from sluice.fundamentals import store as statements_store
    from sluice.fundamentals.store import FundamentalsStore
    from sluice.news import finnhub, live
    from sluice.news.store import NewsStore
    from sluice.prices.store import PriceStore
    from sluice.prices.yahoo import fetch_bars

    statements = FundamentalsStore()
    finnhub_key = os.environ.get("FINNHUB_API_KEY", "").strip()
    news_client = finnhub.Client(finnhub_key, waits=live.WAITS) if finnhub_key else None
    with (
        NewsStore(Path("data/news.db")) as store,
        PriceStore(fetch=fetch_bars) as prices,
        CallCache() as cache,
        _weighting(config, cache, on_event) as weighting,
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
            store, prices, statements, llm, config, collect_news, fetch_statements,
            weighting, on_event=on_event,
        )  # fmt: skip


def _stopped() -> None:
    again = "A run decides as of now, so the next one starts afresh; answers "
    again += "already received come from the cache without paying again."
    typer.echo(f"Stopped. {again}", err=True)
    raise typer.Exit(code=130) from None


@fundamentals_app.command("fetch")
def fundamentals_fetch(
    tickers: Annotated[
        str, typer.Option("--tickers", help="Comma-separated tickers to fetch.")
    ] = ",".join(COMPANIES),
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Where the vendor's answers are kept.")
    ] = Path("data/local/raw/alphavantage"),
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Fetch again what is already stored.")
    ] = False,
) -> None:
    """Fetch quarterly statements from Alpha Vantage: three calls a ticker, 25 a day. Resumable."""
    import os

    from sluice.fundamentals.alphavantage import Client
    from sluice.fundamentals.store import FundamentalsStore, fetch

    key = os.environ.get("ALPHA_VANTAGE_API_KEY", "").strip()
    if not key:
        typer.echo("ALPHA_VANTAGE_API_KEY is not set (put it in .env).", err=True)
        raise typer.Exit(code=2)
    symbols = [t for t in tickers.split(",") if t.strip()]
    result = fetch(symbols, Client(key), FundamentalsStore(raw_dir), refresh=refresh)
    Console().print(f"fetched {result.fetched}, already stored {result.already_stored}")
    for failure in result.failed:
        typer.echo(f"Failed: {failure}", err=True)
    if result.stopped:
        typer.echo(f"Stopped: {result.stopped}. Rerun tomorrow to continue.", err=True)
    if result.stopped or result.failed:
        raise typer.Exit(code=1)


@news_app.command("collect")
def news_collect(
    tickers: Annotated[
        str, typer.Option("--tickers", help="Comma-separated tickers to collect.")
    ] = ",".join(UNIVERSE),
    source: Annotated[
        str, typer.Option("--source", help="yahoo, finnhub or all. finnhub needs FINNHUB_API_KEY.")
    ] = "yahoo",
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = Path("data/news.db"),
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Where raw items are archived as JSONL.")
    ] = Path("data/local/raw"),
    run_log: Annotated[
        Path | None, typer.Option("--run-log", help="Directory for per-run result records.")
    ] = None,
) -> None:
    """Fetch recent news and add it to the store."""
    import os
    from datetime import UTC, datetime

    from sluice.news import finnhub, yahoo
    from sluice.news.archive import write_run_log
    from sluice.news.store import NewsStore

    if source not in ("yahoo", "finnhub", "all"):
        raise typer.BadParameter("choose yahoo, finnhub or all", param_hint="--source")
    symbols = [t for t in tickers.split(",") if t.strip()]
    token = os.environ.get("FINNHUB_API_KEY", "").strip()
    failed = False
    table = Table("source", "ticker", "fetched", "new", "known", "dropped", "error")

    with NewsStore(db) as store:
        runs = []
        if source in ("yahoo", "all"):
            runs.append((yahoo.SOURCE, lambda: yahoo.collect(symbols, store, raw_dir=raw_dir)))
        if source in ("finnhub", "all"):
            if token:
                fetch = finnhub.Client(token).company_news
                runs.append(
                    (finnhub.SOURCE, lambda: finnhub.collect(symbols, store, fetch, raw_dir))
                )
            else:
                # Yahoo still runs: a missing key must not cost the data that needs none.
                typer.echo("FINNHUB_API_KEY is not set; Finnhub was not collected.", err=True)
                failed = True
        for name, run in runs:
            started_at = datetime.now(UTC)
            results = run()
            if run_log is not None:
                write_run_log(run_log, started_at, name, results)
            for r in results:
                failed = failed or r.error is not None
                table.add_row(
                    name,
                    r.ticker,
                    str(r.fetched),
                    str(r.inserted),
                    str(r.skipped),
                    str(r.dropped),
                    r.error or "",
                )
        store.rebuild_clusters()
    Console().print(table)
    if failed:
        raise typer.Exit(code=1)


@news_app.command("import")
def news_import(
    raw_dir: Annotated[
        list[Path] | None,
        typer.Option("--raw-dir", help="Raw JSONL archive to load; may be given more than once."),
    ] = None,
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = Path("data/news.db"),
) -> None:
    """Load archived raw items from every source into the store. Safe to repeat."""
    from sluice.news.freshness import describe, import_directory
    from sluice.news.store import NewsStore

    console = Console()
    with NewsStore(db) as store:
        for directory in raw_dir or [Path("data/raw"), Path("data/local/raw")]:
            for folder, result in import_directory(directory, store):
                console.print(describe(folder, result))
        console.print(f"{store.rebuild_clusters()} articles are reprints of an earlier one")


@news_app.command("resolve-links")
def news_resolve_links(
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Raw JSONL archive holding the Finnhub items.")
    ] = Path("data/raw"),
    limit: Annotated[
        int | None, typer.Option("--limit", help="Follow at most this many links.")
    ] = None,
) -> None:
    """Record where Finnhub's article links lead. Interrupt and rerun freely: it resumes."""
    from rich.progress import Progress

    from sluice.news.finnhub_links import resolve_links

    with Progress() as bar:
        task = bar.add_task("links", total=None)
        result = resolve_links(
            raw_dir,
            limit=limit,
            on_step=lambda done, total: bar.update(task, completed=done, total=total),
        )
    Console().print(
        f"pending {result.pending}, resolved {result.resolved}, dead {result.dead}, "
        f"failed {result.failed}"
    )
    if result.aborted:
        typer.echo(f"Stopped: {result.aborted}. Rerun to continue.", err=True)
        raise typer.Exit(code=1)


@news_app.command("resolve-publishers")
def news_resolve_publishers(
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = Path("data/news.db"),
    raw_dir: Annotated[
        Path,
        typer.Option("--raw-dir", help="Raw archive the attempt log is kept in; import reads it."),
    ] = Path("data/raw"),
    limit: Annotated[
        int | None, typer.Option("--limit", help="Fetch at most this many pages.")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", help="Pages fetched at a time.")] = 1,
) -> None:
    """Read Yahoo-hosted articles' own pages for their true publisher. Resumable."""
    from rich.progress import Progress

    from sluice.news.store import NewsStore
    from sluice.news.yahoo_publishers import resolve_publishers

    with NewsStore(db) as store:
        candidates = store.missing_publisher_urls("finnhub")
        with Progress() as bar:
            task = bar.add_task("pages", total=None)
            result = resolve_publishers(
                store,
                candidates,
                raw_dir,
                limit=limit,
                workers=workers,
                on_step=lambda done, total: bar.update(task, completed=done, total=total),
            )
    Console().print(
        f"pending {result.pending}, found {result.found}, no provider {result.no_provider}, "
        f"dead {result.dead}, failed {result.failed}"
    )
    if result.aborted:
        typer.echo(f"Stopped: {result.aborted}. Rerun to continue.", err=True)
        raise typer.Exit(code=1)


@news_app.command("fit-weights")
def news_fit_weights(
    start: Annotated[
        str, typer.Option("--from", help="First month to fit, YYYY-MM-DD (its month counts).")
    ] = "2025-10-01",
    scoring_config: Annotated[
        str, typer.Option("--scoring-config", help="Jev scoring config the weights are fitted on.")
    ] = "v1",
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = Path("data/news.db"),
    scores_db: Annotated[
        Path, typer.Option("--scores-db", help="SQLite score store.")
    ] = Path("data/local/scores.db"),
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Where the monthly tables are saved.")
    ] = Path("data/local/news_weights"),
    refresh: Annotated[
        bool, typer.Option("--refresh", help="Refit months already saved, too.")
    ] = False,
) -> None:
    """Fit and save one weight table per month start. Saved months are kept as they are."""
    from datetime import UTC, date, datetime

    from sluice.news.store import NewsStore
    from sluice.news.walkforward import monthly_cutoffs, walk_forward_fit
    from sluice.news.weight_tables import fit_missing
    from sluice.prices.store import PriceStore
    from sluice.prices.yahoo import fetch_bars
    from sluice.scoring.store import ScoreStore

    first = datetime.combine(date.fromisoformat(start), datetime.min.time(), tzinfo=UTC)
    cutoffs = monthly_cutoffs(first, datetime.now(UTC))
    with (
        NewsStore(db) as news,
        ScoreStore(scores_db) as scores,
        PriceStore(fetch=fetch_bars) as prices,
    ):
        result = fit_missing(
            cutoffs,
            out_dir,
            scoring_config,
            lambda todo: walk_forward_fit(
                news, scores, prices, list(COMPANIES), todo, config_version=scoring_config
            ),
            refresh=refresh,
        )

    def days(moments: list[datetime]) -> str:
        return ", ".join(f"{m:%Y-%m-%d}" for m in moments) or "-"

    console = Console()
    console.print(f"written: {days(result.written)}")
    console.print(f"kept: {days(result.kept)}")
    console.print(f"too few rows: {days(result.too_few)}")


@news_app.command("backfill")
def news_backfill(
    start: Annotated[
        str | None, typer.Option("--from", help="First day, YYYY-MM-DD. Default: one year ago.")
    ] = None,
    end: Annotated[
        str | None, typer.Option("--to", help="Last day, YYYY-MM-DD. Default: yesterday (UTC).")
    ] = None,
    tickers: Annotated[
        str, typer.Option("--tickers", help="Comma-separated tickers to backfill.")
    ] = ",".join(UNIVERSE),
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Where raw items are archived as JSONL.")
    ] = Path("data/raw"),
    progress: Annotated[
        Path, typer.Option("--progress", help="Record of finished (ticker, day) pairs.")
    ] = Path("data/backfill/finnhub.jsonl"),
) -> None:
    """Archive a year of Finnhub company news. Interrupt and rerun freely: it resumes."""
    import os
    from datetime import UTC, date, datetime, timedelta

    from rich.progress import Progress

    from sluice.news.finnhub import Client, backfill

    token = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not token:
        typer.echo("FINNHUB_API_KEY is not set (put it in .env).", err=True)
        raise typer.Exit(code=2)
    today = datetime.now(UTC).date()
    first = date.fromisoformat(start) if start else today - timedelta(days=365)
    last = date.fromisoformat(end) if end else today - timedelta(days=1)

    with Progress() as bar:
        task = bar.add_task(f"{first} .. {last}", total=None)
        result = backfill(
            [t for t in tickers.split(",") if t.strip()],
            first,
            last,
            Client(token).company_news,
            raw_dir,
            progress,
            on_step=lambda done, total: bar.update(task, completed=done, total=total),
        )
    Console().print(
        f"requested {result.requested}, already done {result.already_done}, "
        f"items {result.items}, newly archived {result.archived}, "
        f"capped days {result.capped}, failed {result.failed}"
    )
    if result.aborted:
        typer.echo(f"Stopped: {result.aborted}. Rerun to continue.", err=True)
    if result.aborted or result.failed:
        raise typer.Exit(code=1)

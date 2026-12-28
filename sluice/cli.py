import sys
from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from sluice import __version__, paths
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
COUNCIL = "Council"
council_app = typer.Typer(help="The council's forward test.", no_args_is_help=True)
app.add_typer(council_app, name="council", rich_help_panel=COUNCIL)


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
    load_dotenv(paths.ENV_FILE)  # API keys live there; real environment variables win
    if ctx.invoked_subcommand is not None:
        return
    if not _in_terminal():  # a pipe or CI: no questions
        typer.echo(ctx.get_help())
        raise typer.Exit()
    _session()


def _in_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _need_home() -> None:
    if problem := paths.home_problem(paths.HOME):
        typer.echo(f"{problem[0].upper()}{problem[1:]}.", err=True)
        raise typer.Exit(code=2)


def _session() -> None:
    """The welcome page, the questions, the live panel and the report (docs/specs/12, 14)."""
    import os
    from datetime import UTC, datetime

    from sluice.news import freshness
    from sluice.session import flow

    console = Console()
    _need_home()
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
    from sluice.session.deps import session_deps
    from sluice.session.panel import Board, council_steps

    decision_time = datetime.now(UTC)
    title = (
        f"sluice · {plan.ticker} · ad hoc, {decision_time:%Y-%m-%d %H:%M} UTC · "
        f"council {council.version}-{council.digest}, not backtested"
    )
    live = session.fits(console)
    board = Board(title, council_steps(council, pipeline), Tally())
    on_event = session.listener(board, console, live)
    checkpointer = open_checkpointer(models=COUNCIL_STATE_MODELS)
    try:
        with session_deps(pipeline, routed_client(os.environ), on_event) as deps:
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


def _stopped() -> None:
    again = "A run decides as of now, so the next one starts afresh; answers "
    again += "already received come from the cache without paying again."
    typer.echo(f"Stopped. {again}", err=True)
    raise typer.Exit(code=130) from None


@app.command("init")
def init() -> None:
    """Set up the API keys: asks for each, checks it, and saves them for this user only."""
    import os
    from getpass import getpass

    from dotenv import dotenv_values

    from sluice.session import keys

    if not _in_terminal():
        typer.echo(f"sluice init asks questions: run it in a terminal, or edit {paths.ENV_FILE}.",
                   err=True)  # fmt: skip
        raise typer.Exit(code=2)
    _need_home()
    console = Console()
    console.print(f"The keys are kept in {paths.ENV_FILE}, readable by you only.", markup=False)
    try:
        new = keys.ask_all(console, os.environ, getpass)
    except (KeyboardInterrupt, EOFError):
        typer.echo("\nStopped; nothing was changed.", err=True)
        raise typer.Exit(code=130) from None
    stored = dotenv_values(paths.ENV_FILE)
    # .env was loaded at the start and does not replace what the shell had set
    shadowed = [k for k in new if os.environ.get(k) and os.environ[k] != (stored.get(k) or "")]
    try:
        keys.save(paths.ENV_FILE, new)
    except OSError as exc:
        typer.echo(f"Cannot write {paths.ENV_FILE}: {exc.strerror or exc}.", err=True)
        raise typer.Exit(code=2) from None
    console.print(f"\nSaved {', '.join(new)}." if new else "\nNo key was changed.", markup=False)
    if shadowed:
        console.print(
            f"Your shell also sets {', '.join(shadowed)}, and that value is used instead of "
            "the one just saved.", style="yellow", markup=False,
        )  # fmt: skip
    if lacking := keys.missing({**os.environ, **new}):
        console.print(f"The council still needs {', '.join(lacking)}: run sluice init again.",
                      style="yellow", markup=False)  # fmt: skip
    else:
        console.print("Ready: run sluice to analyse a stock.", markup=False)


@council_app.command("score")
def council_score(
    council: Annotated[
        str | None,
        typer.Option("--council", help="Council version; default: the one council/CURRENT names."),
    ] = None,
    archive: Annotated[
        Path, typer.Option("--archive", help="The archive of council runs.")
    ] = paths.COUNCIL_ARCHIVE,
    out: Annotated[
        Path, typer.Option("--out", help="Where the Markdown report is written.")
    ] = paths.COUNCIL_SCORES,
    prices_db: Annotated[
        Path, typer.Option("--prices", help="The price store; missing days come from Yahoo.")
    ] = paths.PRICES_DB,
) -> None:
    """Score archived council runs whose ten days are over, against two baselines. Calls no model."""
    from datetime import UTC, datetime

    from sluice.agents import council_score as cs
    from sluice.agents.config import current_council, load_council
    from sluice.prices.store import PriceStore
    from sluice.prices.yahoo import fetch_bars
    from sluice.session import score_report

    config = load_council(council or current_council())
    label = f"{config.version}-{config.digest}"
    runs, malformed = cs.read_archive(archive)
    now = datetime.now(UTC)
    with PriceStore(prices_db, fetch=fetch_bars) as prices:
        scores = cs.score_by_origin(runs, prices, now, config.version, config.digest)
    console = Console()
    if not any(s.scored or s.pending for s in scores.values()):
        console.print(f"No archived runs of council {label} in {archive} to score.", markup=False)
        for line in score_report.skipped(scores, malformed):
            console.print(line, markup=False)
        return
    for part in score_report.terminal(scores, label, malformed):
        console.print(part)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(score_report.markdown(scores, label, now, malformed))
    console.print(f"Written to {out}", markup=False)


@council_app.command("run")
def council_run(
    tickers: Annotated[
        str, typer.Option("--tickers", help="Comma-separated tickers to decide on.")
    ] = ",".join(COMPANIES),
    workers: Annotated[
        int, typer.Option("--workers", min=1, help="How many tickers run at once.")
    ] = 4,
    yes: Annotated[
        bool, typer.Option("--yes", help="Run; without it only the checks and the estimate.")
    ] = False,
    scheduled: Annotated[
        bool,
        typer.Option(
            "--scheduled", help="A run on your fixed schedule: it counts as forward test."
        ),
    ] = False,
) -> None:
    """Run the council on several tickers as of one moment, after the US close (docs/specs/18)."""
    import os
    from datetime import UTC, datetime

    from sluice.agents.council import CouncilDeps, build_council_graph
    from sluice.agents.council_archive import ON_DEMAND, SCHEDULED
    from sluice.agents.council_state import COUNCIL_STATE_MODELS
    from sluice.agents.graph import open_checkpointer
    from sluice.agents.llm import routed_client
    from sluice.costs import Tally
    from sluice.fundamentals.store import FundamentalsStore
    from sluice.news import freshness
    from sluice.session import batch, flow
    from sluice.session.deps import session_deps

    console = Console()
    _need_home()
    current = flow.load_current(os.environ)
    if isinstance(current, str):
        typer.echo(f"Cannot run the council: {current}.", err=True)
        raise typer.Exit(code=2)
    council, pipeline = current
    now = datetime.now(UTC)
    check = batch.preflight(
        batch.unique_tickers(tickers),
        now,
        council,
        FundamentalsStore(),
        news=lambda: freshness.check(datetime.now(UTC)),
        import_news=freshness.import_collected,
        history=lambda ticker: flow.history_check(ticker, now),
        confirmed=yes,
    )
    for note in check.notes:
        console.print(note, markup=False)
    if check.problems:
        for problem in check.problems:
            typer.echo(problem, err=True)
        typer.echo("Nothing run.", err=True)
        raise typer.Exit(code=2)
    estimate = flow.estimate(council)
    console.print(
        f"Council {council.version}-{council.digest} on {len(check.tickers)} tickers: "
        f"{', '.join(check.tickers)}. Each {estimate.describe()}; about "
        f"${estimate.dollars * len(check.tickers):.2f} in all.",
        markup=False,
    )
    origin = SCHEDULED if scheduled else ON_DEMAND
    if scheduled:
        console.print("Archived as scheduled: these runs count for the forward test.")
    else:
        console.print(
            "Archived as on demand, scored apart from the forward test; "
            "add --scheduled for a run on your schedule."
        )
    if not yes:
        console.print("Checks passed. Add --yes to run, decided as of then.", markup=False)
        return
    decision_time = datetime.now(UTC)
    console.print(f"Deciding as of {decision_time:%Y-%m-%d %H:%M} UTC.", markup=False)
    tally, started = Tally(), datetime.now().astimezone()
    checkpointer = open_checkpointer(models=COUNCIL_STATE_MODELS)
    try:
        with session_deps(pipeline, routed_client(os.environ), tally) as deps:
            graph = build_council_graph(CouncilDeps(deps, council), checkpointer)
            result = batch.run_batch(
                graph, council, check.tickers, decision_time, console, workers, origin=origin
            )
    finally:
        checkpointer.conn.close()
    for text in batch.summary(result, tally, started, datetime.now().astimezone(), workers, origin):
        console.print(text, markup=False)
    if result.stopped:
        raise typer.Exit(code=130)
    if result.failed:
        raise typer.Exit(code=1)


@fundamentals_app.command("fetch")
def fundamentals_fetch(
    tickers: Annotated[
        str, typer.Option("--tickers", help="Comma-separated tickers to fetch.")
    ] = ",".join(COMPANIES),
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Where the vendor's answers are kept.")
    ] = paths.STATEMENTS,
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
        typer.echo("ALPHA_VANTAGE_API_KEY is not set: run sluice init.", err=True)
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
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = paths.NEWS_DB,
    raw_dir: Annotated[
        Path, typer.Option("--raw-dir", help="Where raw items are archived as JSONL.")
    ] = paths.LOCAL_RAW,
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
    db: Annotated[Path, typer.Option("--db", help="SQLite news store.")] = paths.NEWS_DB,
) -> None:
    """Load archived raw items from every source into the store. Safe to repeat."""
    from sluice.news.freshness import describe, import_directory
    from sluice.news.store import NewsStore

    console = Console()
    with NewsStore(db) as store:
        for directory in raw_dir or [paths.COLLECTED, paths.LOCAL_RAW]:
            for folder, result in import_directory(directory, store):
                console.print(describe(folder, result))
        console.print(f"{store.rebuild_clusters()} articles are reprints of an earlier one")

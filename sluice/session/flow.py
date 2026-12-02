"""The welcome page and the questions of a terminal session (docs/specs/12, task 13.5).

`sluice` is for users: a ticker, decided now, with the multi-model council
when its keys are set (docs/specs/13), else with the pipeline champion.
`sluice --dev` is for comparing methods: it also asks whether to decide now or
at a past close, and which config, or builds a new one; a council is offered
only for a decision made now.

What can be checked without a terminal (a ticker, a backtest day, a config's
one-line summary, the remembered answers) is a plain function here; `ask`
only puts the questions.
"""

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sluice import __version__
from sluice.agents import configure as cfg
from sluice.agents import council_archive
from sluice.agents.config import (
    CONFIG_ROOT,
    CouncilConfig,
    PipelineConfig,
    current_council,
    load_config,
    load_council,
)
from sluice.agents.scenarios import InsufficientHistory, compute_bands
from sluice.costs import Estimate, analyst_calls, council_estimate
from sluice.evolution.pipelines import champion
from sluice.market_calendar import close_of, last_closed_session
from sluice.news.freshness import Freshness
from sluice.news.labels import BENCHMARK
from sluice.session.panel import model_name
from sluice.session.report import SESSIONS
from sluice.universe import UNIVERSE, canonical

LAST = Path("data/local/session-last.json")
NEW = "__new__"  # the "New..." entry of the config list
COUNCIL = "council:"  # a council's entry in the --dev config list: "council:v1"
TICKER = re.compile(r"[A-Z][A-Z0-9.\-]{0,9}")
BANNER = r"""
     _       _
 ___| |_   _(_) ___ ___
/ __| | | | | |/ __/ _ \
\__ \ | |_| | | (_|  __/
|___/_|\__,_|_|\___\___|
"""


@dataclass(frozen=True)
class Plan:
    ticker: str
    mode: Literal["adhoc", "backtest"]
    day: date | None  # the decision day of a backtest
    config: str  # the pipeline version; a council's own pipeline when `council` is set
    council: str | None = None  # the council version, when the council runs


def welcome(console: Console) -> None:
    body = Text(BANNER.strip("\n"), style="bold cyan")
    body.append(f"\n\nsluice {__version__} · multi-agent equity research\n", style="bold")
    body.append("Gather data → analysts → a multi-model council or a bull/bear debate → a rating\n")
    body.append("A research aid, not trading advice.", style="dim")
    console.print(Panel(body, border_style="cyan", padding=(1, 4)))


def ticker_problem(text: str) -> str | None:
    if not TICKER.fullmatch(canonical(text)):
        return "a ticker such as NVDA or BRK.B"
    return None


def outside_universe(ticker: str) -> bool:
    return canonical(ticker) not in UNIVERSE


def date_problem(text: str, now: datetime) -> str | None:
    """Why `text` cannot be a backtest's decision day as of `now`, or None when it can."""
    try:
        day = date.fromisoformat(text.strip())
    except ValueError:
        return "a date as YYYY-MM-DD"
    if close_of(day) is None:
        return f"{day} is not a trading day"
    if day > last_closed_session(now):
        return f"{day} has not closed yet"
    return None


def config_line(config: PipelineConfig) -> str:
    """One line on what a config runs, for the list to pick from."""
    analysts = "+".join(config.selected_analysts)
    parts = [analysts]
    if "market" in config.selected_analysts:
        parts.append(f"{len(config.prices.selected_indicators)} indicators")
    rounds = config.debate_rounds
    parts.append("no debate" if rounds == 0 else f"{rounds} round{'s' if rounds > 1 else ''}")
    if config.tools is not None:
        parts.append("tools")
    if config.news.weighted:
        parts.append("weighted news")
    return " · ".join(parts)


def config_names(root: Path = CONFIG_ROOT) -> list[str]:
    """Every pipeline config, v1 first."""
    names = cfg.versions(root)
    return sorted(names, key=lambda name: (name != "v1", name))


def council_names(root: Path = CONFIG_ROOT) -> list[str]:
    return sorted(path.stem for path in (root / "council").glob("*.toml"))


def council_line(council: CouncilConfig) -> str:
    """One line on who sits on a council, for the list to pick from."""
    members = " · ".join(council.members)
    return f"{members} → chair {model_name(council.chair.model)} (pipeline {council.pipeline})"


def offer_council(
    ticker: str,
    environ: Mapping[str, str],
    root: Path = CONFIG_ROOT,
    version: str | None = None,
    history: Callable[[CouncilConfig], str | None] | None = None,
) -> tuple[CouncilConfig, PipelineConfig] | str:
    """The council (`version`, by default the current one) and its pipeline, or why not.

    `history`, given a council, says why the ticker's prices cannot set its bands;
    it is asked last, as it may fetch prices.
    """
    if canonical(ticker) == BENCHMARK:
        return f"{BENCHMARK} is the benchmark its scenarios are measured against"
    try:
        council = load_council(version or current_council(root), root)
    except (OSError, ValueError) as exc:
        return f"no council config to run ({exc})"
    pipeline = load_config(council.pipeline, root)
    if missing := [k for k in council.required_keys(pipeline) if not environ.get(k, "").strip()]:
        return f"{', '.join(missing)} not set (put them in .env)"
    if pipeline.news.weighted and (problems := cfg.weighting_problems(pipeline)):
        return "; ".join(problems)
    if history is not None and (problem := history(council)):
        return problem
    return council, pipeline


def history_check(ticker: str, now: datetime) -> Callable[[CouncilConfig], str | None]:
    """Whether `ticker` has the price history a council's bands need as of `now`.

    Prices are fetched when the store lacks them, as the run would. A fetch that
    fails now says nothing about the history: the run itself will report it.
    """

    def check(council: CouncilConfig) -> str | None:
        from sluice.prices.store import PriceStore
        from sluice.prices.yahoo import fetch_bars

        try:
            with PriceStore(fetch=fetch_bars) as prices:
                compute_bands(ticker, now, prices, council.bands, BENCHMARK)
        except InsufficientHistory as exc:
            return f"too short a price history: {exc}"
        except Exception:  # noqa: BLE001 - not a verdict on the history; the run reports it
            return None
        return None

    return check


def estimate(
    council: CouncilConfig, sessions: Path = SESSIONS, archive: Path = council_archive.ARCHIVE
) -> Estimate:
    """The mean cost of this council's archived runs; without any, by assumption."""
    if costs := council_archive.past_costs(council, archive):
        return Estimate(sum(costs) / len(costs), True, runs=len(costs))
    runs = analyst_calls(council.pipeline, sessions)
    return council_estimate(council.members.values(), council.chair.model, runs)


def load_last(path: Path = LAST, root: Path = CONFIG_ROOT) -> dict[str, Any]:
    """The last session's answers, without any that are no longer valid."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    last: dict[str, Any] = {}
    if isinstance(raw.get("ticker"), str) and not ticker_problem(raw["ticker"]):
        last["ticker"] = raw["ticker"]
    if raw.get("mode") in ("adhoc", "backtest"):
        last["mode"] = raw["mode"]
    if isinstance(raw.get("day"), str):
        try:
            last["day"] = date.fromisoformat(raw["day"]).isoformat()
        except ValueError:
            pass
    if raw.get("config") in cfg.versions(root):
        last["config"] = raw["config"]
    if raw.get("council") in council_names(root):
        last["council"] = raw["council"]
    return last


def save_last(plan: Plan, dev: bool, path: Path = LAST) -> None:
    """Remember the answers; a user session only changes the ticker, not what --dev picked."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    if dev:
        data |= asdict(plan) | {"day": plan.day.isoformat() if plan.day else None}
        if plan.council is None:  # a pipeline picked after a council: forget the council
            data.pop("council", None)
    else:
        data["ticker"] = plan.ticker
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def summary(plan: Plan, config: PipelineConfig) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Ticker", plan.ticker)
    when = "now (ad hoc)" if plan.mode == "adhoc" else f"backtest, the close of {plan.day}"
    table.add_row("Decides", when)
    table.add_row("Config", f"{config.version}-{config.digest}")
    table.add_row("", config_line(config))
    return table


def council_summary(
    plan: Plan, council: CouncilConfig, pipeline: PipelineConfig, cost: Estimate
) -> Table:
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Ticker", plan.ticker)
    table.add_row("Decides", "now (ad hoc)")
    table.add_row("Council", f"{council.version}-{council.digest}, not backtested")
    for name, model in council.members.items():
        table.add_row("", f"member {name}: {model_name(model)}")
    table.add_row("", f"chair: {model_name(council.chair.model)}, effort {council.chair.effort}")
    table.add_row("Analysts", f"{pipeline.version}-{pipeline.digest} · {config_line(pipeline)}")
    table.add_row("Estimate", cost.describe())
    return table


def new_config(console: Console, root: Path = CONFIG_ROOT) -> str | None:
    """The new-config questions (once `sluice configure`); the name written, or None."""
    picked = cfg.interview(root)
    if picked is None:
        return None
    base, choices, name = picked
    source = (root / "pipeline" / f"{base.version}.toml").read_text()
    try:
        text = cfg.build_config_text(source, base, choices, name, cfg.now_utc())
    except ValueError as exc:
        console.print(f"Not written: {exc}", markup=False)
        return None
    console.print(f"New config {name}, from {base.version}-{base.digest}:", markup=False)
    for line in cfg.changes(base, choices) or ["no changes"]:
        console.print(f"  {line}", markup=False)
    if not cfg.confirm("Write it?"):
        return None
    path = cfg.write_config(name, text, root)
    cfg.save_last(base.version, choices)
    console.print(f"Wrote {path}.", markup=False)
    return name


def ask(
    console: Console,
    now: datetime,
    dev: bool,
    root: Path = CONFIG_ROOT,
    environ: Mapping[str, str] = os.environ,
    news: Callable[[], Freshness] | None = None,
    import_news: Callable[[], str] | None = None,
) -> Plan | None:
    """The questions, until the user confirms a plan; None when they cancel or cannot run.

    `news` says how fresh the news store is; a decision made now checks it before
    the last question, and `import_news` brings in what was collected but not imported.
    """
    import questionary  # only the interactive session needs it

    def asked(question: questionary.Question) -> Any:
        answer = question.ask()  # None on Ctrl-C or Esc
        if answer is None:
            raise KeyboardInterrupt
        return answer

    last = load_last(root=root)
    try:
        while True:
            ticker = canonical(asked(questionary.text(
                "Ticker:", default=last.get("ticker", "NVDA"),
                validate=lambda text: ticker_problem(text) or True,
            )))  # fmt: skip
            if outside_universe(ticker):
                console.print(f"{ticker} is outside the study's universe: the rating will say so.")
            if dev:
                mode, day, config, council = _developer_questions(
                    asked, console, now, last, root, ticker, environ
                )
            else:
                mode, day = "adhoc", None
                council, config = _council_question(asked, console, ticker, environ, root, now)
                if council is None:
                    config = load_config(champion(root), root)
                    problems = cfg.weighting_problems(config) if config.news.weighted else []
                    for problem in problems:
                        console.print(f"Cannot run {config.version}: {problem}", markup=False)
                    if problems:
                        return None
            plan = Plan(ticker, mode, day, config.version, council.version if council else None)
            shown = (
                council_summary(plan, council, config, estimate(council))
                if council
                else summary(plan, config)
            )
            stale = []
            if news is not None and checks_news(mode):

                def confirm(question: str, default: bool) -> bool:
                    return asked(questionary.confirm(question, default=default))

                stale = news_check(console, confirm, news, import_news)
            console.print(Panel(shown, title="About to run", border_style="cyan"))
            for problem in stale:
                console.print(Text(problem, style="yellow"))
            if stale:  # an analysis without today's news: only on purpose
                return plan if asked(questionary.confirm("Run anyway?", default=False)) else None
            if asked(questionary.confirm("Run it?", default=True)):
                return plan
            last = {"ticker": ticker, "mode": mode, "config": config.version} | (
                {"day": day.isoformat()} if day else {}
            )
            if council:
                last["council"] = council.version
    except KeyboardInterrupt:
        return None


def checks_news(mode: str) -> bool:
    """Only a decision made now needs today's news; a backtest reads the news of its day."""
    return mode == "adhoc"


def news_check(
    console: Console,
    confirm: Callable[[str, bool], bool],
    check: Callable[[], Freshness],
    import_news: Callable[[], str] | None,
) -> list[str]:
    """Offer to import what was collected but not imported; what is still stale after that.

    Nothing here runs git: a repository behind its remote is only reported.
    """
    state = check()
    question = "Import the new news now? (about 10 seconds)"
    if state.unimported and import_news is not None and confirm(question, True):
        try:
            console.print(import_news(), markup=False)
        except Exception as exc:  # noqa: BLE001 - the store is as it was; say so and go on
            console.print(f"Import failed: {exc}", markup=False)
        state = check()
    return state.problems()


def _council_question(asked, console: Console, ticker: str, environ, root: Path, now: datetime):
    """The user session's council question: (council, its pipeline), or (None, None)."""
    import questionary

    offer = offer_council(ticker, environ, root, history=history_check(ticker, now))
    if isinstance(offer, str):
        console.print(f"Multi-model council off: {offer}. Running the champion.", markup=False)
        return None, None
    council, pipeline = offer
    question = f"Use the multi-model council? ({estimate(council).describe()}, not backtested)"
    if asked(questionary.confirm(question, default=True)):
        return council, pipeline
    return None, None


def _developer_questions(
    asked, console: Console, now: datetime, last: dict, root: Path, ticker: str, environ
):
    """--dev only: decide now or at a past close, and with which config (or a new one).

    Returns the mode, the day, the pipeline config and the council (None unless one was picked).
    """
    import questionary

    mode = asked(questionary.select(
        "Decide as of when?",
        choices=[
            questionary.Choice("Now (ad hoc)", value="adhoc"),
            questionary.Choice("At a past close (backtest)", value="backtest"),
        ],
        default=last.get("mode", "backtest"),
    ))  # fmt: skip
    day = None
    if mode == "backtest":
        day = date.fromisoformat(asked(questionary.text(
            "Decision day (YYYY-MM-DD):",
            default=last.get("day", last_closed_session(now).isoformat()),
            validate=lambda text: date_problem(text, now) or True,
        )).strip())  # fmt: skip
    while True:
        names = config_names(root)
        listed = [
            questionary.Choice(f"{n:<14} {config_line(load_config(n, root))}", value=n)
            for n in names
        ]
        councils = council_names(root) if mode == "adhoc" else []  # never backtested
        for version in councils:
            line = council_line(load_council(version, root))
            listed.append(
                questionary.Choice(f"{'council ' + version:<14} {line}", COUNCIL + version)
            )
        listed.append(questionary.Choice("New...  pick analysts, indicators, depth", NEW))
        default = last.get("config", "v1")
        if last.get("council") in councils:
            default = COUNCIL + last["council"]
        name = asked(questionary.select(
            "Which pipeline config?", choices=listed, default=default,
        ))  # fmt: skip
        if name.startswith(COUNCIL):
            version = name.removeprefix(COUNCIL)
            offer = offer_council(ticker, environ, root, version, history_check(ticker, now))
            if isinstance(offer, str):
                console.print(f"Cannot run council {version}: {offer}", markup=False)
                continue
            council, pipeline = offer
            return mode, day, pipeline, council
        if name == NEW:
            name = new_config(console, root)
            if name is None:
                continue
        config = load_config(name, root)
        problems = cfg.weighting_problems(config) if config.news.weighted else []
        for problem in problems:
            console.print(f"Cannot run {name}: {problem}", markup=False)
        if not problems:
            return mode, day, config, None

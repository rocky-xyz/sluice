"""The welcome page and the questions of a terminal session (docs/specs/12, 14).

`sluice` runs the multi-model council (docs/specs/13) on one ticker, decided
now. What does not depend on the ticker (the council's config, the keys its
models need) is checked before any question; what does (the benchmark, the
price history behind the bands) right after the ticker is given.

What can be checked without a terminal (a ticker, the remembered ticker, the
council and its summary) is a plain function here; `ask` only puts the questions.
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sluice import __version__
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
from sluice.news.freshness import Freshness
from sluice.news.labels import BENCHMARK
from sluice.session.panel import model_name
from sluice.session.report import SESSIONS
from sluice.universe import UNIVERSE, canonical

LAST = Path("data/local/session-last.json")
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
    council: str  # the council version


def welcome(console: Console) -> None:
    body = Text(BANNER.strip("\n"), style="bold cyan")
    body.append(f"\n\nsluice {__version__} · multi-agent equity research\n", style="bold")
    body.append("Gather data → analysts → a multi-model council → a rating\n")
    body.append("A research aid, not trading advice.", style="dim")
    console.print(Panel(body, border_style="cyan", padding=(1, 4)))


def ticker_problem(text: str) -> str | None:
    if not TICKER.fullmatch(canonical(text)):
        return "a ticker such as NVDA or BRK.B"
    return None


def outside_universe(ticker: str) -> bool:
    return canonical(ticker) not in UNIVERSE


def config_line(config: PipelineConfig) -> str:
    """One line on what the council's analysts run."""
    parts = ["+".join(config.selected_analysts)]
    if "market" in config.selected_analysts:
        parts.append(f"{len(config.prices.selected_indicators)} indicators")
    if config.tools is not None:
        parts.append("tools")
    return " · ".join(parts)


def load_current(
    environ: Mapping[str, str], root: Path = CONFIG_ROOT
) -> tuple[CouncilConfig, PipelineConfig] | str:
    """The current council and its pipeline, or why it cannot run: no config, or a key missing."""
    try:
        council = load_council(current_council(root), root)
    except (OSError, ValueError) as exc:
        return f"no council config to run ({exc})"
    pipeline = load_config(council.pipeline, root)
    if missing := [k for k in council.required_keys(pipeline) if not environ.get(k, "").strip()]:
        return f"{', '.join(missing)} not set (put them in .env)"
    return council, pipeline


def council_problem(
    ticker: str,
    council: CouncilConfig,
    history: Callable[[CouncilConfig], str | None] | None = None,
) -> str | None:
    """Why the council cannot decide on `ticker`, or None when it can.

    `history`, given the council, says why the ticker's prices cannot set its
    bands; it is asked last, as it may fetch prices.
    """
    if canonical(ticker) == BENCHMARK:
        return f"{BENCHMARK} is the benchmark its scenarios are measured against"
    if history is not None:
        return history(council)
    return None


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


def load_last(path: Path = LAST) -> dict[str, Any]:
    """The last session's ticker, when it is still a ticker."""
    try:
        raw = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("ticker"), str) and not ticker_problem(raw["ticker"]):
        return {"ticker": raw["ticker"]}
    return {}


def save_last(plan: Plan, path: Path = LAST) -> None:
    """Remember the ticker; anything else the file holds is kept as it is."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data["ticker"] = plan.ticker
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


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


def ask(
    console: Console,
    now: datetime,
    council: CouncilConfig,
    pipeline: PipelineConfig,
    news: Callable[[], Freshness] | None = None,
    import_news: Callable[[], str] | None = None,
) -> Plan | None:
    """The questions, until the user confirms a plan; None when they cancel or cannot run.

    `news` says how fresh the news store is, checked before the last question;
    `import_news` brings in what was collected but not imported.
    """
    import questionary  # only the interactive session needs it

    def asked(question: questionary.Question) -> Any:
        answer = question.ask()  # None on Ctrl-C or Esc
        if answer is None:
            raise KeyboardInterrupt
        return answer

    def confirm(question: str, default: bool) -> bool:
        return asked(questionary.confirm(question, default=default))

    last = load_last()
    try:
        while True:
            ticker = canonical(asked(questionary.text(
                "Ticker:", default=last.get("ticker", "NVDA"),
                validate=lambda text: ticker_problem(text) or True,
            )))  # fmt: skip
            if outside_universe(ticker):
                console.print(f"{ticker} is outside the study's universe: the rating will say so.")
            if problem := council_problem(ticker, council, history_check(ticker, now)):
                console.print(f"Cannot run the council on {ticker}: {problem}", markup=False)
                return None
            plan = Plan(ticker, council.version)
            stale = news_check(console, confirm, news, import_news) if news is not None else []
            shown = council_summary(plan, council, pipeline, estimate(council))
            console.print(Panel(shown, title="About to run", border_style="cyan"))
            for problem in stale:
                console.print(Text(problem, style="yellow"))
            if stale:  # an analysis without today's news: only on purpose
                return plan if confirm("Run anyway?", False) else None
            if confirm("Run it?", True):
                return plan
            last = {"ticker": ticker}
    except KeyboardInterrupt:
        return None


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

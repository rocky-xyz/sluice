"""The full report printed after a terminal session's run, and its saved state (docs/specs/12).

Four sections, each a set of panels: what went in, the analysts' reports, the
debate, and the research manager's decision. The whole state is written as
JSON next to it, as `sluice analyze --out` used to.
"""

import json
from pathlib import Path

from rich.console import Group, RenderableType
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from sluice.agents import roles, scenarios
from sluice.agents.config import CouncilConfig
from sluice.agents.council_state import CouncilState, dump_council_state
from sluice.agents.state import PipelineState, dump_state
from sluice.news.labels import BENCHMARK
from sluice.session.panel import LABELS, model_name

SESSIONS = Path("data/local/sessions")
RATING_STYLES = {
    "buy": "bold green",
    "overweight": "green",
    "hold": "yellow",
    "underweight": "red",
    "sell": "bold red",
}


def save(state: PipelineState, root: Path = SESSIONS) -> Path:
    return _write(state["meta"].run_id, dump_state(state), root)


def save_council(state: CouncilState, root: Path = SESSIONS) -> Path:
    return _write(state["meta"].run_id, dump_council_state(state), root)


def _write(run_id: str, saved: dict, root: Path) -> Path:
    path = root / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n")
    return path


def _section(title: str, style: str) -> Panel:
    return Panel(Text(title, style="bold"), border_style=style)


def inputs_section(state: PipelineState) -> list[RenderableType]:
    meta, inputs = state["meta"], state.get("inputs")
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Run", meta.run_id)
    if inputs is not None:
        as_of = f" (as of {inputs.prices_as_of})" if inputs.prices_as_of else ""
        table.add_row("Price indicators", f"{len(inputs.prices)}{as_of}")
        table.add_row("News items", str(len(inputs.news)))
        table.add_row("Fundamental figures", str(len(inputs.fundamentals)))
        for signal in inputs.signals:
            table.add_row(
                signal.ref,
                f"{signal.value:+.2e} over {signal.n_items} scored items "
                f"(weights as of {signal.weights_as_of:%Y-%m-%d})",
            )
        for gap in inputs.gaps:
            table.add_row(Text(f"Gap in {gap.kind}", style="yellow"), gap.reason)
    return [_section("I. Inputs", "cyan"), Panel(table, border_style="blue")]


def reports_section(state: PipelineState) -> list[RenderableType]:
    reports = state.get("reports") or {}
    if not reports:
        return []
    out: list[RenderableType] = [_section("II. Analyst reports", "cyan")]
    for role in (roles.MARKET_ANALYST, roles.NEWS_ANALYST, roles.FUNDAMENTALS_ANALYST):
        channel = roles.ANALYSTS[role]
        if (report := reports.get(channel)) is not None:
            style = "dim" if report.no_data else "blue"
            out.append(Panel(Markdown(report.text), title=LABELS[role], border_style=style))
    return out


def debate_section(state: PipelineState) -> list[RenderableType]:
    turns = state.get("debate") or []
    if not turns:
        return []
    out: list[RenderableType] = [_section("III. Debate", "magenta")]
    for turn in turns:
        title = f"{LABELS[turn.side]}, round {turn.round}"
        style = "green" if turn.side == roles.BULL else "red"
        out.append(Panel(Markdown(turn.text), title=title, border_style=style))
    return out


def decision_section(state: PipelineState) -> list[RenderableType]:
    decision, meta = state.get("decision"), state["meta"]
    out: list[RenderableType] = [_section("IV. Research manager", "green")]
    if decision is None:
        out.append(Panel(Text(f"No rating: {meta.failure}", style="bold red"), border_style="red"))
        return out
    parts = [*_rating_parts(decision), *_notes(decision)]
    out.append(Panel(Group(*parts), border_style="green"))
    return out


def _rating_parts(decision) -> list[RenderableType]:
    """Rating, confidence, evidence and rationale: the research manager's or the chair's."""
    head = Text.assemble(
        (decision.rating, RATING_STYLES.get(decision.rating, "bold")),
        f"   confidence {decision.confidence:.2f}",
    )
    evidence = Table(show_header=False, box=None, padding=(0, 1))
    for item in decision.evidence:
        mark = Text("+", style="green") if item.direction == "bullish" else Text("-", style="red")
        evidence.add_row(mark, item.claim, Text(" ".join(item.refs), style="dim"))
    return [head, Text(""), evidence, Text(""), Markdown(decision.rationale)]


def _notes(decision) -> list[RenderableType]:
    return [Text(f"Note: {note}", style="yellow") for note in decision.notes]


def full_report(state: PipelineState) -> list[RenderableType]:
    return [
        *inputs_section(state),
        *reports_section(state),
        *debate_section(state),
        *decision_section(state),
    ]


# --- a council run (docs/specs/13, task 14.7) ---


def _percent(log_excess: float) -> str:
    return f"{scenarios.as_percent(log_excess):+.1f}%"


def scenarios_section(state: CouncilState, council: CouncilConfig) -> list[RenderableType]:
    bands, views, pooled = state.get("bands"), state.get("views") or {}, state.get("aggregate")
    if bands is None or not views:
        return []
    out: list[RenderableType] = [_section("III. Scenarios", "magenta")]
    lines = Text(
        f"Excess return over {BENCHMARK}, next open to the close {scenarios.HORIZON} trading "
        f"days later: up above {_percent(bands.upper)}, base {_percent(bands.lower)} to "
        f"{_percent(bands.upper)}, down below {_percent(bands.lower)}.\n"
        f"Scale {100 * bands.sigma:.1f}% (1.4826 × MAD of {bands.samples} ten-day returns "
        f"through {bands.through})."
    )
    # In the chair's order, under the labels it saw, so that "Member A" in its text can be found.
    labels = state.get("labels") or {}
    label_of = {member: label for label, member in labels.items()}
    names = [labels[label] for label in sorted(labels)] or list(council.members)
    names = [name for name in names if name in views]

    def who(name: str) -> str:
        return f"{label_of[name]} · {name}" if name in label_of else name

    table = Table(box=None, padding=(0, 2))
    table.add_column("")
    for name in names:
        table.add_column(f"{who(name)}\n{model_name(council.members[name])}", justify="right")
    if pooled is not None:
        table.add_column("median", justify="right", style="bold")
    for scenario in scenarios.SCENARIOS:
        row = [f"{getattr(views[n], scenario).probability:.2f}" for n in names]
        if pooled is not None:
            row.append(f"{pooled.probabilities[scenario]:.2f}")
        table.add_row(scenario, *row)
    if pooled is not None:
        median_tilt = pooled.probabilities["up"] - pooled.probabilities["down"]
        tilts = [f"{pooled.tilts[n]:+.2f}" for n in names]
        table.add_row("tilt", *tilts, f"{median_tilt:+.2f}")
    parts: list[RenderableType] = [lines, Text(""), table]
    if pooled is not None:
        parts += [Text(""), Text(f"Dispersion {pooled.dispersion:.2f} ({pooled.level})")]
    out.append(Panel(Group(*parts), border_style="magenta"))
    for name in names:
        title = f"Member {who(name)} ({model_name(council.members[name])})"
        out.append(Panel(Text(views[name].summary), title=title, border_style="blue"))
    return out


def chair_section(state: CouncilState, council: CouncilConfig) -> list[RenderableType]:
    chair, meta = state.get("chair"), state["meta"]
    title = f"IV. Chair ({model_name(council.chair.model)})"
    out: list[RenderableType] = [_section(title, "green")]
    if chair is None:
        out.append(Panel(Text(f"No rating: {meta.failure}", style="bold red"), border_style="red"))
        return out
    parts = [
        *_rating_parts(chair),
        Text(""),
        Text("Consensus", style="bold"),
        Markdown(chair.consensus),
        Text(""),
        Text("Disagreements", style="bold"),
        Markdown(chair.disagreements),
    ]
    if chair.watch:
        parts += [
            Text(""),
            Text("Watch", style="bold"),
            *(Text(f"- {item}") for item in chair.watch),
        ]
    parts += _notes(chair)
    out.append(Panel(Group(*parts), border_style="green"))
    return out


def council_report(state: CouncilState, council: CouncilConfig) -> list[RenderableType]:
    heading = f"Multi-model council {council.version}-{council.digest} — not backtested"
    return [
        Panel(Text(heading, style="bold"), border_style="yellow"),
        *inputs_section(state),
        *reports_section(state),
        *scenarios_section(state, council),
        *chair_section(state, council),
    ]

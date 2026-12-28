"""The forward test's scores, for the terminal and as Markdown (docs/specs/18).

Both show the scheduled runs first, which are the forward test, then the
on-demand ones apart (docs/specs/20). Each part has the same summary: how many runs are scored over how many decision
days, each forecaster's mean RPS and log score, its edge over the volatility
baseline with an interval, the chair's direction, and what is still pending.
The Markdown file adds one line per scored run.
"""

from collections.abc import Mapping
from datetime import datetime

from rich.console import RenderableType
from rich.table import Table
from rich.text import Text

from sluice.agents import council_score as cs
from sluice.agents.council_archive import ON_DEMAND, ORIGINS, SCHEDULED
from sluice.agents.scenarios import as_percent

MIN_DAYS = 20  # fewer decision days: the report says no conclusion can be drawn yet
TOO_FEW = (
    f"Fewer than {MIN_DAYS} decision days: these numbers are noise, not a conclusion "
    "(docs/specs/18)."
)

KIND = {SCHEDULED: "scheduled", ON_DEMAND: "on-demand"}
TITLE = {SCHEDULED: "Scheduled runs: the forward test", ON_DEMAND: "On-demand runs"}
SELECTED = (
    "Made when the user wanted a look, often because something had happened: "
    "a biased sample, not a result of the forward test."
)


def label(name: str) -> str:
    if name.startswith(cs.MEMBER):
        return "member " + name.removeprefix(cs.MEMBER)
    return {cs.POOLED: "pooled", cs.VOLATILITY: "baseline: volatility",
            cs.UNIFORM: "baseline: 1/3 each"}[name]  # fmt: skip


def _edge(interval: cs.Interval | None) -> str:
    if interval is None:
        return "–"
    return f"{interval.mean:+.4f} [{interval.low:+.4f}, {interval.high:+.4f}]"


def rows(scores: cs.Scores) -> list[tuple[str, str, str, str]]:
    """One row per forecaster: name, mean RPS (runs), mean log score, edge over volatility."""
    out = []
    for name in scores.forecasters():
        rps, runs = scores.mean(name, "rps")
        log, _ = scores.mean(name, "log")
        edge = "–" if name == cs.VOLATILITY else _edge(scores.edge(name))
        out.append((label(name), f"{rps:.4f} ({runs})", f"{log:.3f}", edge))
    return out


def headline(scores: cs.Scores, origin: str) -> list[str]:
    """How much one origin's scores rest on."""
    kind = KIND[origin]
    days = len({s.run.day for s in scores.scored})
    if scores.scored:
        lines = [f"{len(scores.scored)} {kind} runs scored over {days} decision days."]
    else:
        lines = [f"No {kind} runs to score yet."]
    if scores.pending:
        ready = [p.ready for p in scores.pending if p.ready is not None]
        when = f"; the first can be scored after {min(ready):%Y-%m-%d %H:%M} UTC" if ready else ""
        lines.append(f"{len(scores.pending)} pending{when}.")
    if scores.scored and days < MIN_DAYS:
        lines.append(TOO_FEW)
    if scores.scored and origin == ON_DEMAND:
        lines.append(SELECTED)
    return lines


def skipped(scores: Mapping[str, cs.Scores], malformed: int) -> list[str]:
    """What the archive holds that was not scored, whatever its origin."""
    lines = []
    if others := sum(s.other_versions for s in scores.values()):
        lines.append(f"Skipped {others} runs of another council version.")
    if malformed:
        lines.append(f"Skipped {malformed} archive lines that could not be read.")
    return lines


def chair_line(scores: cs.Scores) -> str:
    record = scores.chair()
    rate = f"{record.hits}/{record.called}" if record.called else "no non-hold ratings"
    means = ", ".join(
        f"{rating} {as_percent(y):+.1f}% ({n})" for rating, (y, n) in sorted(record.mean_y.items())
    )
    return f"Chair's direction right: {rate}. Mean excess return by rating: {means}."


def terminal(
    scores: Mapping[str, cs.Scores], council: str, malformed: int = 0
) -> list[RenderableType]:
    parts: list[RenderableType] = [Text(f"Council {council}")]
    for origin in ORIGINS:
        parts += [Text(""), Text(TITLE[origin], style="bold"), *_section(scores[origin], origin)]
    if notes := skipped(scores, malformed):
        parts += [Text(""), *(Text(line) for line in notes)]
    return parts


def _section(scores: cs.Scores, origin: str) -> list[RenderableType]:
    parts: list[RenderableType] = [Text(line) for line in headline(scores, origin)]
    if scores.scored:
        table = Table(title="Lower RPS and log score are better; edge above 0 beats volatility")
        for column in ("forecaster", "mean RPS (runs)", "mean log score",
                       "edge over volatility [90%]"):  # fmt: skip
            table.add_column(column)
        for row in rows(scores):
            table.add_row(*row)
        parts += [table, Text(chair_line(scores))]
    for p in scores.pending:
        parts.append(Text(f"  pending {p.run.ticker} {p.run.decision_time:%Y-%m-%d %H:%M}: "
                          f"{p.reason}"))  # fmt: skip
    return parts


def _p(p: cs.Probabilities | None) -> str:
    return "–" if p is None else " / ".join(f"{p[s]:.2f}" for s in cs.ORDER)


def markdown(
    scores: Mapping[str, cs.Scores], council: str, now: datetime, malformed: int = 0
) -> str:
    out = [f"# Council forward test: {council}", "", f"Scored {now:%Y-%m-%d %H:%M} UTC."]
    for origin in ORIGINS:
        out += ["", f"## {TITLE[origin]}", "", *_markdown_section(scores[origin], origin)]
    if notes := skipped(scores, malformed):
        out += ["", *(line + "  " for line in notes)]
    return "\n".join(out) + "\n"


def _markdown_section(scores: cs.Scores, origin: str) -> list[str]:
    out = [line + "  " for line in headline(scores, origin)]
    if scores.scored:
        out += ["", "| forecaster | mean RPS (runs) | mean log score | edge over volatility [90%] |",
                "|---|---|---|---|"]  # fmt: skip
        out += [f"| {' | '.join(row)} |" for row in rows(scores)]
        header = (
            "| ticker | decided (UTC) | excess return | scenario | pooled down/base/up "
            "| volatility down/base/up | rating |"
        )
        out += ["", chair_line(scores), "", "### Runs", "", header, "|---|---|---|---|---|---|---|"]
        for s in sorted(scores.scored, key=lambda s: (s.run.decision_time, s.run.ticker)):
            out.append(
                f"| {s.run.ticker} | {s.run.decision_time:%Y-%m-%d %H:%M} "
                f"| {as_percent(s.outcome.y):+.2f}% | {s.outcome.scenario} "
                f"| {_p(s.forecasts[cs.POOLED])} | {_p(s.forecasts.get(cs.VOLATILITY))} "
                f"| {s.run.rating} |"
            )
    if scores.pending:
        out += ["", "### Pending", ""]
        out += [f"- {p.run.ticker} {p.run.decision_time:%Y-%m-%d %H:%M} UTC: {p.reason}"
                for p in scores.pending]  # fmt: skip
    return out

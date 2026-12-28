"""Scoring the council's archived runs once their ten days are over (docs/specs/18).

The council cannot be backtested, so it is tested forward: each run's
probabilities are kept in the archive, and once the window they are about has
closed, the outcome is measured as the bands were: the 10-day log excess return
over the benchmark from the next open to the tenth session's close.

Each run is scored for every forecaster: the pooled view, each member, and two
baselines that use no model, the stock's recent volatility and one third each.
The ranked probability score (RPS) is the main measure, the log score a second
one; a forecaster's edge over the volatility baseline gets an interval from
resampling whole decision days. Nothing here calls a model.

Runs made on a schedule and runs made on demand are scored apart and never
added up (docs/specs/20): a run made because something happened says how the
council does on such days, not on ordinary ones.
"""

import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from random import Random

from sluice.agents.council_archive import ON_DEMAND, ORIGINS
from sluice.agents.council_state import MIN_PROBABILITY
from sluice.agents.scenarios import HORIZON
from sluice.market_calendar import close_of, last_closed_session, next_open_after, nth_trading_day
from sluice.news.labels import BENCHMARK
from sluice.news.timeutil import ET
from sluice.prices.store import PriceStore

ORDER = ("down", "base", "up")  # the scenarios from the lowest outcome to the highest
FLOOR = MIN_PROBABILITY  # the members' own minimum: no forecaster is scored on a zero
VOL_DAYS = 20  # daily excess returns behind the volatility baseline
LEVEL = 0.90  # of the interval on the edge over the volatility baseline
DRAWS = 2000
SEED = 0

POOLED = "pooled"
VOLATILITY = "baseline:volatility"
UNIFORM = "baseline:uniform"
MEMBER = "member:"  # + the member's name
DIRECTION = {"buy": 1, "overweight": 1, "hold": 0, "underweight": -1, "sell": -1}

Probabilities = dict[str, float]  # scenario -> probability


# --- the archive ---


@dataclass(frozen=True)
class Run:
    """What scoring needs from one archive line."""

    run_id: str
    ticker: str
    decision_time: datetime
    version: str
    digest: str
    lower: float
    upper: float
    pooled: Probabilities
    members: dict[str, Probabilities]
    rating: str
    origin: str  # one of `ORIGINS`

    @property
    def day(self) -> date:
        """The decision day, in New York: runs of one day share the market's moves."""
        return self.decision_time.astimezone(ET).date()


def _probabilities(raw: dict) -> Probabilities:
    return {scenario: float(raw[scenario]) for scenario in ORDER}


def _run(row: dict) -> Run:
    decision_time = datetime.fromisoformat(row["decision_time"])
    if decision_time.tzinfo is None:
        raise ValueError("decision time without a UTC offset")
    origin = row.get("origin", ON_DEMAND)  # the lines before it was kept were trials
    if origin not in ORIGINS:
        raise ValueError(f"unknown origin: {origin}")
    return Run(
        run_id=row["run_id"],
        ticker=row["ticker"],
        decision_time=decision_time,
        version=row["council_version"],
        digest=row["council_digest"],
        lower=float(row["bands"]["lower"]),
        upper=float(row["bands"]["upper"]),
        pooled=_probabilities(row["aggregate"]),
        members={name: _probabilities(view) for name, view in row["members"].items()},
        rating=row["chair"]["rating"],
        origin=origin,
    )


def read_archive(path: Path) -> tuple[list[Run], int]:
    """The archive's runs, and how many lines could not be read (skipped, not fatal)."""
    if not path.exists():
        return [], 0
    runs, malformed = [], 0
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            runs.append(_run(json.loads(line)))
        except (ValueError, KeyError, TypeError, AttributeError):
            malformed += 1
    return runs, malformed


# --- one run's outcome ---


@dataclass(frozen=True)
class Pending:
    """A run that cannot be scored yet: its window is open, or a price is missing."""

    run: Run
    ready: datetime | None  # when the window closes; None when it has closed already
    reason: str


@dataclass(frozen=True)
class Outcome:
    entry: date  # the first session, whose open the return starts from
    exit: date  # the tenth, whose close it ends at
    y: float  # log excess return over the benchmark
    scenario: str


def window(decision_time: datetime) -> tuple[date, date]:
    entry = next_open_after(decision_time)
    return entry, nth_trading_day(entry, HORIZON)


def scenario_of(y: float, lower: float, upper: float) -> str:
    """Above `upper` is up, below `lower` down; on a bound it is still base."""
    if y > upper:
        return "up"
    if y < lower:
        return "down"
    return "base"


def outcome(run: Run, prices: PriceStore, now: datetime) -> Outcome | Pending:
    entry, exit_ = window(run.decision_time)
    ready = close_of(exit_)
    if ready is None or ready > now:
        return Pending(run, ready, f"the window closes at {ready:%Y-%m-%d %H:%M} UTC")
    returns = []
    for ticker in (run.ticker, BENCHMARK):
        first, last = prices.get(ticker, entry), prices.get(ticker, exit_)
        if first is None or last is None:
            missing = entry if first is None else exit_
            return Pending(run, None, f"no {ticker} price for {missing}")
        returns.append(math.log(last.close / first.open))
    y = returns[0] - returns[1]
    return Outcome(entry, exit_, y, scenario_of(y, run.lower, run.upper))


# --- forecasts and their scores ---


def floored(p: Probabilities) -> Probabilities:
    """Each probability raised to at least `FLOOR`, then all three rescaled to add up to 1."""
    raised = {scenario: max(p[scenario], FLOOR) for scenario in ORDER}
    total = sum(raised.values())
    return {scenario: value / total for scenario, value in raised.items()}


def rps(p: Probabilities, scenario: str) -> float:
    """Ranked probability score over down < base < up: 0 is perfect, 1 the worst."""
    f1, f2 = p["down"], p["down"] + p["base"]
    o1, o2 = float(scenario == "down"), float(scenario in ("down", "base"))
    return ((f1 - o1) ** 2 + (f2 - o2) ** 2) / 2


def log_score(p: Probabilities, scenario: str) -> float:
    return -math.log(p[scenario])


def volatility_baseline(run: Run, prices: PriceStore) -> Probabilities | None:
    """The scenarios' chances if the 10-day excess return were normal, centred on 0, with
    the spread of the last `VOL_DAYS` daily excess returns. None when they are not all there."""
    through = last_closed_session(run.decision_time)
    closes = [
        {bar.day: bar.close for bar in prices.history(ticker, through, VOL_DAYS + 1)}
        for ticker in (run.ticker, BENCHMARK)
    ]
    days = sorted(set(closes[0]) & set(closes[1]))
    if len(days) < VOL_DAYS + 1:
        return None
    stock, bench = closes
    daily = [
        math.log(stock[day] / stock[before]) - math.log(bench[day] / bench[before])
        for before, day in pairwise(days)
    ]
    spread = statistics.stdev(daily) * math.sqrt(HORIZON)
    if spread == 0:
        return None
    normal = statistics.NormalDist(0, spread)
    down, up = normal.cdf(run.lower), 1 - normal.cdf(run.upper)
    return {"down": down, "base": 1 - down - up, "up": up}


UNIFORM_P: Probabilities = dict.fromkeys(ORDER, 1 / 3)


@dataclass(frozen=True)
class Scored:
    run: Run
    outcome: Outcome
    forecasts: dict[str, Probabilities]  # floored, by forecaster; no volatility one if missing
    rps: dict[str, float]
    log: dict[str, float]


def score_run(run: Run, result: Outcome, volatility: Probabilities | None) -> Scored:
    forecasts = {POOLED: run.pooled}
    forecasts |= {MEMBER + name: p for name, p in run.members.items()}
    if volatility is not None:
        forecasts[VOLATILITY] = volatility
    forecasts[UNIFORM] = UNIFORM_P
    forecasts = {name: floored(p) for name, p in forecasts.items()}
    return Scored(
        run=run,
        outcome=result,
        forecasts=forecasts,
        rps={name: rps(p, result.scenario) for name, p in forecasts.items()},
        log={name: log_score(p, result.scenario) for name, p in forecasts.items()},
    )


# --- the edge over the volatility baseline ---


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    runs: int
    days: int


def _quantile(ordered: list[float], q: float) -> float:
    """Linear interpolation between the closest ranks of a sorted list."""
    position = q * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def bootstrap_means(by_day: dict[date, list[float]], draws: int, seed: int) -> list[float]:
    """The mean of each redraw of whole days, with replacement, as many days as there are.

    A day's values always come or go together, since stocks decided on the
    same day share that day's market.
    """
    days = sorted(day for day, values in by_day.items() if values)
    rng = Random(seed)
    means = []
    for _ in range(draws):
        drawn = [v for day in rng.choices(days, k=len(days)) for v in by_day[day]]
        means.append(statistics.fmean(drawn))
    return means


def block_bootstrap(
    by_day: dict[date, list[float]], draws: int = DRAWS, seed: int = SEED, level: float = LEVEL
) -> Interval | None:
    """The mean of all values, and an interval from `bootstrap_means`."""
    days = sorted(day for day, values in by_day.items() if values)
    if not days:
        return None
    values = [v for day in days for v in by_day[day]]
    means = sorted(bootstrap_means(by_day, draws, seed))
    tail = (1 - level) / 2
    return Interval(
        mean=statistics.fmean(values),
        low=_quantile(means, tail),
        high=_quantile(means, 1 - tail),
        runs=len(values),
        days=len(days),
    )


# --- the chair's direction ---


@dataclass(frozen=True)
class ChairRecord:
    hits: int
    called: int  # runs rated other than hold
    mean_y: dict[str, tuple[float, int]]  # rating -> mean outcome and how many runs


def chair_record(scored: list[Scored]) -> ChairRecord:
    """A bullish rating hits when y > 0, a bearish one when y < 0; hold is not counted."""
    hits = called = 0
    by_rating: dict[str, list[float]] = {}
    for s in scored:
        y, direction = s.outcome.y, DIRECTION[s.run.rating]
        by_rating.setdefault(s.run.rating, []).append(y)
        if direction:
            called += 1
            hits += direction * y > 0
    mean_y = {r: (statistics.fmean(ys), len(ys)) for r, ys in by_rating.items()}
    return ChairRecord(hits, called, mean_y)


# --- every run ---


@dataclass
class Scores:
    scored: list[Scored] = field(default_factory=list)
    pending: list[Pending] = field(default_factory=list)
    other_versions: int = 0  # archived runs of another council version or digest

    def forecasters(self) -> list[str]:
        """Pooled first, then the members, then the baselines."""
        seen = {name for s in self.scored for name in s.forecasts}
        members = sorted(name for name in seen if name.startswith(MEMBER))
        return [n for n in (POOLED, *members, VOLATILITY, UNIFORM) if n in seen]

    def mean(self, name: str, measure: str = "rps") -> tuple[float, int] | None:
        """The forecaster's mean score over the runs it has one for, and how many runs."""
        values = [getattr(s, measure)[name] for s in self.scored if name in s.forecasts]
        return (statistics.fmean(values), len(values)) if values else None

    def edge(self, name: str) -> Interval | None:
        """Mean of RPS(volatility) − RPS(name), over runs with both: above 0 is better."""
        by_day: dict[date, list[float]] = {}
        for s in self.scored:
            if VOLATILITY in s.rps and name in s.rps:
                by_day.setdefault(s.run.day, []).append(s.rps[VOLATILITY] - s.rps[name])
        return block_bootstrap(by_day)

    def chair(self) -> ChairRecord:
        return chair_record(self.scored)


def score(runs: list[Run], prices: PriceStore, now: datetime, version: str, digest: str) -> Scores:
    """Score this council's runs whose windows have closed; the rest are pending."""
    scores = Scores()
    for run in runs:
        if (run.version, run.digest) != (version, digest):
            scores.other_versions += 1
            continue
        result = outcome(run, prices, now)
        if isinstance(result, Pending):
            scores.pending.append(result)
            continue
        scores.scored.append(score_run(run, result, volatility_baseline(run, prices)))
    return scores


def score_by_origin(
    runs: list[Run], prices: PriceStore, now: datetime, version: str, digest: str
) -> dict[str, Scores]:
    """`score` of each origin's runs alone, as if the archive held no others."""
    return {
        origin: score([r for r in runs if r.origin == origin], prices, now, version, digest)
        for origin in ORIGINS
    }

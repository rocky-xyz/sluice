"""The council's numbers (docs/specs/13-multi-model.md): bands, pooling, dispersion, order.

Three scenarios for the 10-day log excess return over the benchmark, from the
next open to the tenth session's close (as `sluice.news.labels`): up above
+k·σ̂, down below −k·σ̂, base in between. σ̂ is a robust scale, 1.4826 × the
median absolute deviation of the stock's trailing 10-day close-to-close log
excess returns, using only sessions closed by the decision time. Members give
each scenario a probability; code pools them by the median and measures how
far apart they are. Everything here is a pure function of its arguments except
`compute_bands`, which reads the price store.
"""

import hashlib
import math
import statistics
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from itertools import combinations
from string import ascii_uppercase
from typing import Literal

from pydantic import BaseModel, ConfigDict

from sluice.agents.config import BandsConfig, DispersionConfig
from sluice.market_calendar import last_closed_session
from sluice.prices.store import PriceStore

HORIZON = 10  # trading days: the label's horizon and the return the scale is measured on
MAD_TO_SIGMA = 1.4826  # makes the MAD estimate the standard deviation of a normal distribution
SCENARIOS = ("up", "base", "down")
Scenario = Literal["up", "base", "down"]
Level = Literal["low", "medium", "high"]


class InsufficientHistory(ValueError):
    """Too few usable 10-day returns to set the bands; no model should be called."""


class Bands(BaseModel):
    """Bounds on the 10-day log excess return: up above `upper`, down below `lower`."""

    model_config = ConfigDict(frozen=True)

    sigma: float  # 1.4826 × MAD
    lower: float  # = −upper
    upper: float
    samples: int  # 10-day returns used
    through: date  # the last close used


class Aggregate(BaseModel):
    """The members pooled: per-scenario medians renormalised, and how far apart they are."""

    model_config = ConfigDict(frozen=True)

    probabilities: dict[Scenario, float]  # sums to 1
    tilts: dict[str, float]  # member -> p(up) − p(down), after normalising its answer
    dispersion: float  # mean pairwise total-variation distance, 0 to 1
    level: Level


def as_percent(log_excess: float) -> float:
    """How much more (or less) than the benchmark, in percent: 100 × (eˣ − 1)."""
    return 100 * math.expm1(log_excess)


def bands_from_closes(
    stock: Sequence[tuple[date, float]],
    benchmark: Sequence[tuple[date, float]],
    config: BandsConfig,
) -> Bands:
    """Bands from two close series, oldest first, already cut at the last usable close.

    Days only one series has are skipped, so a sample next to a gap spans a
    little more than ten sessions. The last `window_days` returns are used.
    """
    bench = dict(benchmark)
    joined = [(day, close, bench[day]) for day, close in stock if day in bench]
    returns = [
        math.log(s / s0) - math.log(b / b0)
        for (_, s0, b0), (_, s, b) in zip(joined, joined[HORIZON:], strict=False)
    ][-config.window_days :]
    if len(returns) < config.min_samples:
        prices = (
            f"{len(joined)} trading days of prices since {joined[0][0]}" if joined else "no prices"
        )
        raise InsufficientHistory(
            f"{len(returns)} ten-day returns to set the bands on ({prices}); "
            f"{config.min_samples} needed, about a year of trading"
        )
    centre = statistics.median(returns)
    sigma = MAD_TO_SIGMA * statistics.median(abs(r - centre) for r in returns)
    upper = config.k * sigma
    return Bands(
        sigma=sigma, lower=-upper, upper=upper, samples=len(returns), through=joined[-1][0]
    )


def compute_bands(
    ticker: str,
    decision_time: datetime,
    prices: PriceStore,
    config: BandsConfig,
    benchmark: str,
) -> Bands:
    """The bands as of `decision_time`: only sessions closed by then are read."""
    through = last_closed_session(decision_time)
    limit = config.window_days + HORIZON

    def closes(symbol: str) -> list[tuple[date, float]]:
        return [(bar.day, bar.close) for bar in prices.history(symbol, through, limit)]

    return bands_from_closes(closes(ticker), closes(benchmark), config)


def _normalised(probabilities: Mapping[str, float]) -> dict[str, float]:
    total = sum(probabilities[s] for s in SCENARIOS)
    return {s: probabilities[s] / total for s in SCENARIOS}


def dispersion_level(dispersion: float, config: DispersionConfig) -> Level:
    """Below `low` is low, above `high` is high; a value on a threshold is medium."""
    if dispersion < config.low:
        return "low"
    if dispersion > config.high:
        return "high"
    return "medium"


def aggregate(members: Mapping[str, Mapping[str, float]], config: DispersionConfig) -> Aggregate:
    """Pool the members' probabilities (member -> scenario -> probability).

    Each member's answer is normalised first. Per scenario the median across
    members is taken (the mean of the middle two for an even count), then the
    three are renormalised. Dispersion is the mean over member pairs of
    ½ Σ |p − q|.
    """
    if len(members) < 2:
        raise ValueError("pooling needs at least two members")
    views = {name: _normalised(p) for name, p in members.items()}
    medians = {s: statistics.median(v[s] for v in views.values()) for s in SCENARIOS}
    total = sum(medians.values())
    distances = [
        sum(abs(p[s] - q[s]) for s in SCENARIOS) / 2 for p, q in combinations(views.values(), 2)
    ]
    dispersion = statistics.fmean(distances)
    return Aggregate(
        probabilities={s: medians[s] / total for s in SCENARIOS},
        tilts={name: v["up"] - v["down"] for name, v in views.items()},
        dispersion=dispersion,
        level=dispersion_level(dispersion, config),
    )


def anonymous_labels(run_id: str, members: Sequence[str]) -> dict[str, str]:
    """Label -> member for the chair: A, B, C ... in an order set by the run id's hash.

    The same run always gets the same order, so its chair call stays cached;
    another run gets another order, so no member keeps the first place.
    """
    if len(members) > len(ascii_uppercase):
        raise ValueError("more members than labels")
    order = sorted(
        members, key=lambda name: hashlib.sha256(f"{run_id}\0{name}".encode()).hexdigest()
    )
    return dict(zip(ascii_uppercase, order, strict=False))

"""What one command spent, in dollars (docs/specs/12, task 13.3).

Only calls made by this command count: a `Tally` hears every answer the LLM
and Jev caches hand out (sluice.agents.events) and keeps the cached ones
apart, so a batch that resumes, or a run already in its checkpoint, adds
nothing it did not pay for now.

DeepSeek charges by the hour in Beijing: list price on weekdays 9:00-12:00 and
14:00-18:00, half price otherwise. China's public holidays are off-peak too
but cannot be known offline, so they count as weekdays here and are
overestimated. Input tokens are all priced as missing DeepSeek's own prompt
cache, whose hits are cheaper; that also overestimates a little. Claude and
the models reached through OpenRouter cost the same at any hour.
"""

import json
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sluice.agents.events import Event, JevCalled, LLMCalled

BEIJING = ZoneInfo("Asia/Shanghai")
# Dollars per million tokens (input, output) at peak hours, from DeepSeek's price list on
# 2026-10-14 (moved here from sluice.agents.batch).
PEAK_PRICES = {"deepseek-flash": (0.3, 1.2), "deepseek-v4-pro": (1.32, 3.96)}
OFF_PEAK = 0.5  # share of the list price outside peak hours; DeepSeek only
# Dollars per million tokens (input, output) whatever the hour: the council's Claude chair and
# its members through OpenRouter (docs/specs/13), as listed by Anthropic and OpenRouter on
# 2026-12-02.
FLAT_PRICES = {
    "claude-opus-5-5": (4.0, 20.0),
    "openrouter:google/gemini-4-argon": (4.0, 20.0),
    "openrouter:qwen/qwen4-max": (1.425, 4.275),
}
PEAK_HOURS = ((time(9), time(12)), (time(14), time(18)))  # Beijing, Monday to Friday
# Jev bills input tokens only: 132.6M of them cost $5.57 in the full scoring (ADR 018).
JEV_PER_MILLION = 5.57 / 132.6


def is_peak(moment: datetime) -> bool:
    local = moment.astimezone(BEIJING)
    return local.weekday() < 5 and any(start <= local.time() < end for start, end in PEAK_HOURS)


def peak_share(start: datetime, end: datetime) -> float:
    """The share of [start, end] that falls in peak hours; at one instant, 1 or 0."""
    if end <= start:
        return 1.0 if is_peak(start) else 0.0
    first, last = start.astimezone(BEIJING), end.astimezone(BEIJING)
    overlap = timedelta()
    day = first.date()
    while day <= last.date():
        if day.weekday() < 5:
            for open_, close in PEAK_HOURS:
                lo = max(first, datetime.combine(day, open_, BEIJING))
                hi = min(last, datetime.combine(day, close, BEIJING))
                overlap += max(hi - lo, timedelta())
        day += timedelta(days=1)
    return overlap / (last - first)


@dataclass
class Usage:
    new_calls: int = 0
    cached_calls: int = 0
    new_in: int = 0  # tokens of the calls made now: the ones paid for
    new_out: int = 0
    all_in: int = 0  # tokens of every answer handed out, cached ones included
    all_out: int = 0

    def add(self, input_tokens: int, output_tokens: int, cached: bool) -> None:
        if cached:
            self.cached_calls += 1
        else:
            self.new_calls += 1
            self.new_in += input_tokens
            self.new_out += output_tokens
        self.all_in += input_tokens
        self.all_out += output_tokens


class Tally:
    """Calls and tokens of one command, from the cache events of any thread.

    Pass it as the `on_event` of `CachedLLM` and `CachedJev`; read it with `snapshot`.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._llm: dict[str, Usage] = {}
        self._jev = Usage()

    def __call__(self, event: Event) -> None:
        with self._lock:
            if isinstance(event, LLMCalled):
                usage = self._llm.setdefault(event.model, Usage())
                usage.add(event.input_tokens, event.output_tokens, event.cached)
            elif isinstance(event, JevCalled):
                self._jev.add(event.input_tokens, event.output_tokens, event.cached)

    def snapshot(self) -> tuple[dict[str, Usage], Usage]:
        """Copies: per LLM model, and Jev."""
        with self._lock:
            llm = {model: Usage(**vars(u)) for model, u in sorted(self._llm.items())}
            return llm, Usage(**vars(self._jev))


@dataclass(frozen=True)
class Spend:
    low: float  # every DeepSeek call at the cheapest price the command's hours allow
    high: float
    share: float  # of the command's time in peak hours
    unpriced: tuple[str, ...] = ()  # models without a price; left out of the sum

    def describe(self) -> str:
        if self.low == self.high:  # one price applied, or nothing was spent
            when = {1.0: " (peak)", 0.0: " (off-peak)"}.get(self.share, "")
            text = f"about ${self.high:.2f}{when}"
        else:
            text = f"${self.low:.2f} to ${self.high:.2f} (ran across peak and off-peak hours)"
        if self.unpriced:
            text += f"; no price for {', '.join(self.unpriced)}"
        return text


def spend(tally: Tally, start: datetime, end: datetime) -> Spend:
    """Dollars for the calls made between `start` and `end`, DeepSeek by the hour, the rest flat."""
    llm, jev = tally.snapshot()

    def dollars(prices: dict[str, tuple[float, float]]) -> float:
        return sum(
            (u.new_in * prices[m][0] + u.new_out * prices[m][1]) / 1_000_000
            for m, u in llm.items()
            if m in prices
        )

    peak = dollars(PEAK_PRICES)
    flat = jev.new_in * JEV_PER_MILLION / 1_000_000 + dollars(FLAT_PRICES)
    unpriced = tuple(
        m for m, u in llm.items() if m not in PEAK_PRICES and m not in FLAT_PRICES and u.new_calls
    )
    share = peak_share(start, end)
    low = peak * (1 if share == 1 else OFF_PEAK) + flat
    high = peak * (OFF_PEAK if share == 0 else 1) + flat
    return Spend(low, high, share, unpriced)


# --- a council run's cost before and after (docs/specs/13, task 14.7) ---

# Assumed tokens (input, output) of one call, for a council not yet archived. Rounded up from
# the 14.8 trial runs (2026-12-02): members 1.6-2.9k in and 0.9-6.5k out (DeepSeek's
# reasoning the most), the chair 5.2-7.0k in and 1.2-2.1k out.
MEMBER_TOKENS = (3_000, 3_000)
CHAIR_TOKENS = (7_000, 2_500)
ANALYST_ROLES = ("market_analyst", "news_analyst", "fundamentals_analyst")


def list_price(model: str) -> tuple[float, float] | None:
    """Dollars per million tokens (input, output): DeepSeek at peak, the rest flat; None if unknown."""
    return PEAK_PRICES.get(model) or FLAT_PRICES.get(model)


def at_list_price(calls: Iterable[tuple[str, int, int]]) -> tuple[float, tuple[str, ...]]:
    """Dollars for (model, input tokens, output tokens) at list price, and the unpriced models.

    DeepSeek is priced at peak: an upper bound, the hour of a call not being known afterwards.
    """
    total, unpriced = 0.0, set()
    for model, tokens_in, tokens_out in calls:
        if (price := list_price(model)) is None:
            unpriced.add(model)
            continue
        total += (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000
    return total, tuple(sorted(unpriced))


@dataclass(frozen=True)
class Estimate:
    dollars: float
    analysts_included: bool  # False: no saved run of the pipeline to average
    unpriced: tuple[str, ...] = ()
    runs: int = 0  # archived runs the figure is the mean of; 0: by assumption

    def describe(self) -> str:
        if self.runs:
            return f"about ${self.dollars:.2f}, the mean of {self.runs} run{'s' * (self.runs > 1)}"
        text = f"about ${self.dollars:.2f} at peak prices"
        if not self.analysts_included:
            text += ", analysts not included"
        if self.unpriced:
            text += f"; no price for {', '.join(self.unpriced)}"
        return text


def analyst_calls(pipeline_version: str, sessions: Path) -> list[list[tuple[str, int, int]]]:
    """The analysts' calls of each saved run of `pipeline_version`, one list per run."""
    runs = []
    for path in sorted(sessions.glob("*.json")):
        try:
            saved = json.loads(path.read_text())
            if saved["meta"]["config_version"] != pipeline_version:
                continue
            calls = [
                (call["model"], call["input_tokens"], call["output_tokens"])
                for call in saved["usage"]
                if call["role"] in ANALYST_ROLES
            ]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if calls:
            runs.append(calls)
    return runs


def council_estimate(members: Iterable[str], chair: str, analyst_runs: list) -> Estimate:
    """What a council run should cost: members and chair by assumption, analysts by history.

    `analyst_runs` is `analyst_calls` of the council's pipeline: their mean cost is used.
    """
    calls = [(model, *MEMBER_TOKENS) for model in members] + [(chair, *CHAIR_TOKENS)]
    dollars, unpriced = at_list_price(calls)
    spent = [at_list_price(run) for run in analyst_runs]
    if spent:
        dollars += sum(d for d, _ in spent) / len(spent)
        unpriced = tuple(sorted({*unpriced, *(m for _, u in spent for m in u)}))
    return Estimate(dollars, bool(spent), unpriced)

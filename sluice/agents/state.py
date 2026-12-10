import operator
import re
from datetime import date, datetime
from typing import Annotated, Literal, TypedDict

from pydantic import AwareDatetime, BaseModel, Field

from sluice.news.models import Session
from sluice.news.timeutil import to_utc

RunMode = Literal["backtest", "adhoc"]
Status = Literal["ok", "failed"]
Rating = Literal["buy", "overweight", "hold", "underweight", "sell"]
GapKind = Literal["prices", "news", "fundamentals"]
FigureUnit = Literal["amount", "ratio", "points", "multiple"]

# How a source is cited in a report: [N48213], [P:rsi14], [F:revenue_q], [S:news_signal]
# or several at once, separated by commas or semicolons: [N1, N2], [N1; N2].
_REF = re.compile(r"N\d+|[PFS]:\w+")
_BRACKETS = re.compile(r"\[([^\[\]]*)\]")
_SEPARATOR = re.compile(r"[,;]")
# An item that is meant as a reference id even when it is not a valid one: [S], [N12x], [S:].
_REF_LIKE = re.compile(r"N\d|[PFS]:|[NPFS]$")


class Meta(BaseModel):
    run_id: str
    ticker: str
    decision_time: AwareDatetime
    mode: RunMode
    config_version: str
    config_digest: str
    repeat: int = Field(ge=0)
    status: Status = "ok"
    failure: str | None = None


class NewsInput(BaseModel):
    """One news item exactly as the news analyst saw it."""

    ref: str  # "N" + the article's id in the news store
    title: str
    summary: str | None
    publisher: str | None
    published_at: AwareDatetime
    session: Session | None
    reprint_count: int


class PriceInput(BaseModel):
    """One price indicator exactly as the market analyst will see it."""

    ref: str  # "P:" + the indicator's name
    name: str
    value: float


class FundamentalInput(BaseModel):
    """One figure from the financial statements exactly as the fundamentals analyst saw it."""

    ref: str  # "F:" + the figure's name
    name: str
    value: float
    unit: FigureUnit
    currency: str | None  # of an amount
    quarter_end: date  # the quarter it belongs to; for a four-quarter figure, the latest
    visible_from: date  # the first day that quarter counted as published


class PriceDay(BaseModel):
    """One day of get_price_history: its return and volume ratio, never the price level."""

    ref: str  # "P:day_" + the date as YYYYMMDD
    day: date
    ret: float  # close over the previous close, minus 1, on adjusted prices
    volume_ratio: float | None  # volume over the average of the 20 days before; None if short


class ToolUse(BaseModel):
    """One tool call an analyst made (docs/specs/08-agent-harness.md, task 9.4)."""

    role: str
    step: int = Field(ge=1)  # the analyst's n-th call
    tool: str
    arguments: dict  # as used, after any cut to the limits
    refs: list[str]  # what it may now cite
    notes: list[str] = []
    error: str | None = None
    items: list[PriceInput | PriceDay | NewsInput | FundamentalInput] = []


class Gap(BaseModel):
    kind: GapKind
    reason: str


class Inputs(BaseModel):
    """What code noted before the analysts: the data an ad-hoc run could not bring in.

    The analysts fetch their own data with tools; what they got is in `retrieved`.
    """

    gaps: list[Gap] = []


class Report(BaseModel):
    text: str
    no_data: bool = False  # written by code because there was nothing to analyse


class Evidence(BaseModel):
    claim: str = Field(min_length=1)
    # What the claim says about the stock, whatever the rating.
    direction: Literal["bullish", "bearish"]
    refs: list[str] = Field(min_length=1)


class Verdict(BaseModel):
    """A rating and what it rests on: the core of the chair's answer."""

    rating: Rating
    confidence: float = Field(ge=0, le=1)
    evidence: list[Evidence] = Field(min_length=1)
    rationale: str = Field(min_length=1)


class Call(BaseModel):
    role: str
    model: str
    input_tokens: int
    output_tokens: int
    cached: bool


def merge_meta(old: Meta | None, new: Meta) -> Meta:
    """A run that failed anywhere stays failed, also when parallel nodes report in one step."""
    if old is None or old.status == "ok":
        return new
    if new.status == "ok" or new.failure == old.failure:
        return old
    return old.model_copy(update={"failure": f"{old.failure}; {new.failure}"})


def merge_reports(old: dict[str, Report] | None, new: dict[str, Report]) -> dict[str, Report]:
    return {**(old or {}), **new}


class AnalystState(TypedDict, total=False):
    """The channels up to the analysts, shared with the council's own state.

    Channels with a merge rule may be written by parallel nodes.
    """

    meta: Annotated[Meta, merge_meta]
    inputs: Inputs
    reports: Annotated[dict[str, Report], merge_reports]
    usage: Annotated[list[Call], operator.add]
    retrieved: Annotated[list[ToolUse], operator.add]  # the analysts' tool calls


# Every class stored in a channel; the checkpointer needs the list to read them back.
STATE_MODELS = (
    Meta,
    PriceInput,
    NewsInput,
    FundamentalInput,
    Gap,
    Inputs,
    Report,
    Evidence,
    Call,
    PriceDay,
    ToolUse,
    Verdict,
)


def make_run_id(
    ticker: str, decision_time: datetime, config_version: str, config_digest: str, repeat: int
) -> str:
    """The same run parameters always give the same id, so a re-run finds its checkpoint.

    The digest is part of it: a config file edited in place is a different run.
    """
    stamp = to_utc(decision_time).strftime("%Y%m%dT%H%MZ")
    return f"{ticker}_{stamp}_{config_version}-{config_digest}_r{repeat}"


def _bracketed(text: str) -> list[tuple[str, list[str]]]:
    """Every square-bracketed group in `text`, with its items."""
    return [
        (match.group(0), [item.strip() for item in _SEPARATOR.split(match.group(1))])
        for match in _BRACKETS.finditer(text)
    ]


def _is_citation(items: list[str]) -> bool:
    return all(_REF.fullmatch(item) for item in items)


def cited_refs(text: str) -> set[str]:
    """Reference ids cited in square brackets in a report."""
    return {item for _, items in _bracketed(text) if _is_citation(items) for item in items}


def malformed_citations(text: str) -> list[str]:
    """Bracketed groups that try to cite but are not all valid ids, such as [S] or [N1, see N2].

    Other brackets, such as [sic] or a word ending like remain[s], are left alone.
    """
    return [
        group
        for group, items in _bracketed(text)
        if not _is_citation(items) and any(_REF_LIKE.match(item) for item in items)
    ]

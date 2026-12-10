"""What the council's analysts and later roles share: names, lines, prompts and checks.

The analysts' tool results are laid out by `_price_line`, `_news_line` and
`_figure_line`; what comes after the analysts reads their reports through
`reports_prompt` and may cite only what `citable_refs` allows.
"""

from datetime import datetime

from sluice.agents.config import ANALYST_KEYS, PipelineConfig
from sluice.agents.llm import LLMError, LLMResponse
from sluice.agents.state import (
    Call,
    FundamentalInput,
    Inputs,
    Meta,
    NewsInput,
    PriceInput,
    Report,
    ToolUse,
    cited_refs,
)
from sluice.news.timeutil import ET
from sluice.universe import UNIVERSE

MARKET_ANALYST = "market_analyst"
NEWS_ANALYST = "news_analyst"
FUNDAMENTALS_ANALYST = "fundamentals_analyst"
OUTSIDE_UNIVERSE = "Outside the studied universe: there is no backtest evidence for this ticker."
# Each analyst and the channel key of its report.
ANALYSTS = {MARKET_ANALYST: "market", NEWS_ANALYST: "news", FUNDAMENTALS_ANALYST: "fundamentals"}


PRICE_LABELS = {
    "ret_5d": "return over the last 5 trading days",
    "ret_20d": "return over the last 20 trading days",
    "ret_60d": "return over the last 60 trading days",
    "excess_5d": "return minus the S&P 500 ETF's over the last 5 trading days",
    "excess_20d": "return minus the S&P 500 ETF's over the last 20 trading days",
    "excess_60d": "return minus the S&P 500 ETF's over the last 60 trading days",
    "vol_20d": "annualised volatility of the last 20 daily returns",
    "vs_sma50": "last close relative to its 50-day average",
    "vs_sma200": "last close relative to its 200-day average",
    "rsi_14": "14-day RSI (0 to 100)",
    "volume_ratio_20d": "last day's volume relative to the average of the 20 days before",
    "macd_hist_pct": "MACD histogram (12, 26, 9) relative to the last close",
    "bb_pctb_20": "where the last close sits in the 20-day Bollinger band "
    "(0 lower band, 1 upper band)",
    "bb_width_20": "width of the 20-day Bollinger band relative to its middle line",
    "atr_14_pct": "14-day average true range relative to the last close",
    "vs_ema10": "last close relative to its 10-day exponential average",
    "range_250d": "where the last close sits between the lowest low and the highest high "
    "of the last 250 trading days (0 lowest, 1 highest)",
    "kdj_k": "KDJ K line (9, 3, 3; 0 to 100)",
    "kdj_d": "KDJ D line (9, 3, 3; 0 to 100)",
}


FIGURE_LABELS = {
    "revenue": "revenue",
    "revenue_yoy": "revenue, change from the same quarter a year earlier",
    "gross_margin": "gross margin",
    "gross_margin_yoy": "gross margin, change from the same quarter a year earlier",
    "operating_margin": "operating margin",
    "operating_margin_yoy": "operating margin, change from the same quarter a year earlier",
    "net_income": "net income",
    "net_income_yoy": "net income, change from the same quarter a year earlier",
    "fcf": "free cash flow",
    "fcf_yoy": "free cash flow, change from the same quarter a year earlier",
    "pe_ttm": "market value over net income of the last four quarters",
    "ps_ttm": "market value over revenue of the last four quarters",
}


def _eastern(moment: datetime) -> str:
    return moment.astimezone(ET).strftime("%Y-%m-%d %H:%M ET")


def _header(meta: Meta) -> str:
    return f"Stock: {meta.ticker}\nDecision time: {_eastern(meta.decision_time)}"


def _calls(role: str, model: str, answers: list[LLMResponse]) -> list[Call]:
    return [
        Call(
            role=role,
            model=model,
            input_tokens=answer.input_tokens,
            output_tokens=answer.output_tokens,
            cached=answer.cached,
        )
        for answer in answers
    ]


def _failed(meta: Meta, role: str, error: LLMError, model: str) -> dict:
    """The update of a role that could not produce its output: the run ends without a rating."""
    return {
        "meta": meta.model_copy(update={"status": "failed", "failure": f"{role}: {error}"}),
        "usage": _calls(role, model, error.answers),
    }


def _price_line(item: PriceInput) -> str:
    if item.name.startswith(("rsi_", "kdj_")):
        shown = f"{item.value:.1f}"
    elif item.name.startswith("volume_ratio_"):
        shown = f"{item.value:.2f}x"
    elif item.name.startswith(("vol_", "bb_width_", "atr_")):
        shown = f"{item.value:.2%}"
    elif item.name.startswith(("bb_pctb_", "range_")):
        shown = f"{item.value:.2f}"
    else:
        shown = f"{item.value:+.2%}"
    return f"[{item.ref}] {PRICE_LABELS.get(item.name, item.name)}: {shown}"


def _news_line(item: NewsInput) -> str:
    facts = [_eastern(item.published_at), item.publisher or "publisher unknown"]
    if item.session:
        facts.append(f"session: {item.session}")
    if item.reprint_count:
        facts.append(f"reprints: {item.reprint_count}")
    lines = [f"[{item.ref}] " + " | ".join(facts), item.title]
    if item.summary:
        lines.append(item.summary)
    return "\n".join(lines)


def _figure_line(item: FundamentalInput) -> str:
    base = item.name.rsplit("_q", 1)[0]
    if item.unit == "amount":
        shown = f"{item.value:,.0f} {item.currency}"
    elif item.unit == "points":
        shown = f"{item.value * 100:+.2f} percentage points"
    elif item.unit == "multiple":
        shown = f"{item.value:.1f}x"
    else:
        shown = f"{item.value:+.2%}" if base.endswith("_yoy") else f"{item.value:.2%}"
    period = "four quarters to" if item.unit == "multiple" else "quarter ended"
    return f"[{item.ref}] {FIGURE_LABELS.get(base, base)}, {period} {item.quarter_end}: {shown}"


def has_data(reports: dict[str, Report]) -> bool:
    return any(not report.no_data for report in reports.values())


def citable_refs(reports: dict[str, Report], retrieved: list[ToolUse] | None = None) -> set[str]:
    """What roles after the analysts may cite: ids that a report cites and a tool returned.

    Reports were checked against what the analysts' tools returned (docs/specs/08),
    so these all exist there.
    """
    known = {ref for use in retrieved or [] for ref in use.refs}
    return set().union(*(cited_refs(r.text) for r in reports.values())) & known


def absent_analysts(config: PipelineConfig) -> list[str]:
    """The analysts the config leaves out, in the fixed order (task 11.4)."""
    return [key for key in ANALYST_KEYS if key not in config.selected_analysts]


def reports_prompt(meta: Meta, reports: dict[str, Report], absent: list[str] | None = None) -> str:
    """The analysts' reports: nobody after the analysts sees their sources.

    `absent` names the analysts the config left out. Said outright, so that a missing
    news report is not read as there having been no news.
    """
    parts = [_header(meta)]
    if absent:
        parts.append(
            f"This run has no {' or '.join(absent)} analyst; "
            "that says nothing about the stock either way."
        )
    for name, report in sorted(reports.items()):
        marker = " (no data)" if report.no_data else ""
        parts.append(f"## {name} report{marker}\n{report.text}")
    return "\n\n".join(parts)


def decision_notes(meta: Meta, inputs: Inputs) -> list[str]:
    """What code adds to a rating: coverage gaps and, ad hoc, a ticker outside the universe."""
    notes = [f"Gap in {gap.kind}: {gap.reason}." for gap in inputs.gaps]
    if meta.mode == "adhoc" and meta.ticker not in UNIVERSE:
        notes.append(OUTSIDE_UNIVERSE)
    return notes
